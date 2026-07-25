# Experiment Log: Test 5 SanaTransformerBlock Forward Failure
**Date:** 2026-04-13  
**Branch:** dit_training_real  
**Test:** `python tests/SANA_Falqon/test_sana_falqon.py --device npu --tests transformer_block`

---

## The Problem

Test 5 (`run_sana_transformer_block_test`) fails on NPU with:

```
Max abs diff: ~0.71
Tolerance: atol=1e-3, rtol=1e-3
```

### What Passes (individually compiled, each in isolation)

| Test | Status |
|------|--------|
| Test 2: linear_attention | PASSES, max diff < 1e-7 |
| Test 3: cross_attention  | PASSES, max diff < 1e-7 |
| Test 4: mixffn (GLUMBConv) | PASSES, max diff < 1e-7 |
| Test 5: SanaTransformerBlock (full block) | **FAILS, max diff ≈ 0.71** |

The individual operations work correctly in isolation. Only the **combined compilation** of the full block fails.

---

## Block Structure (SanaTransformerBlock.forward)

```
timestep → chunk(6) → shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

hidden_states [1, 64, 64]
  → norm1 (LayerNorm) + scale_msa/shift_msa modulation
  → attn1 (SanaLinearAttnProcessor — linear self-attention)
  → hidden_states + gate_msa * attn_output

  → attn2 (cross-attention, encoder_hidden_states [1, 16, 64])
  → hidden_states + attn_output

  → norm2 (LayerNorm) + scale_mlp/shift_mlp modulation
  → unflatten(1, (8,8)) → permute(0,3,1,2) → [1, 64, 8, 8] channels_last
  → GLUMBConv (ff):
      conv_inverted  [1×1, 64→320]
      SiLU
      conv_depth     [3×3 depthwise, 320→320, groups=320]
      chunk(2) → hidden [1, 160, 8, 8], gate [1, 160, 8, 8]
      hidden * SiLU(gate)
      conv_point     [1×1, 160→64, no bias]
      + residual
  → flatten(2,3) → permute(0,2,1) → [1, 64, 64]
  → hidden_states + gate_mlp * ff_output
```

Config values (`SMALL_SANA_CONFIG`):
- `dim = INNER_DIM = 64` (4 heads × 16 head_dim)
- `mlp_ratio = 2.5` → `hidden_channels = int(64*2.5) = 160`
- `conv_depth groups = 320` (depthwise, 2×hidden_channels)

---

## Hypotheses

### Hypothesis 1: Buffer Aliasing (Most Likely)

During Test 5 compilation, many `UserWarning: inductor::_reinterpret_tensor` warnings appear:
```
UserWarning: Detected input==output aliasing in inductor::_reinterpret_tensor...
```
This does NOT appear in Tests 2/3/4 because each is compiled independently with fewer intermediate buffers.

When Inductor reuses a buffer that is still needed (i.e., aliases an input to an output), Spike writes the kernel result into the buffer before the consumer has read it. This would corrupt intermediate tensors and cause large numerical errors.

### Hypothesis 2: Depthwise Conv with groups=320

The depthwise conv in GLUMBConv has groups=320. When compiled inside the full block (rather than in isolation as in Test 4), the input tensor to the depthwise conv may arrive with different strides, buffer ownership, or aliasing state that causes the NPU codegen to produce incorrect results.

The key question: does the isolated Test 4 (mixffn) run the exact same conv (groups=320, same shapes) that would appear in Test 5?

### Hypothesis 3: channels_last Format Propagation

The input to GLUMBConv in Test 5 comes from:
```python
norm_hidden_states.unflatten(1, (8,8)).permute(0,3,1,2)
```
This produces channels_last strides. However, in the full compiled graph, the permute may be fused away or the buffer may be reused differently compared to Test 4 where the channels_last tensor is constructed explicitly.

---

## Debugging Attempted

### Bisection (BLOCKED)
Attempted to manually step through the block and compare intermediate outputs between CPU and NPU after each operation. This failed because:

- Calling `cpu_block(hidden_states=hidden_cpu, ...)` in **eager mode** (outside `torch.compile`) raises:
  ```
  RuntimeError: The size of tensor a (128) must match the size of tensor b (32)
  ```
  in `SanaLinearAttnProcessor2_0`, where `norm_q` (RMSNorm weight=[head_dim]) is applied to the query tensor after reshape.

- The original Test 5 code calls `cpu_block(...)` in eager mode AND IT WORKS. The exact reason it fails in standalone scripts is unknown — likely a model state or import order difference.

- Setting `torch._inductor.config.allow_buffer_reuse = False` before `import torch_openreg` still causes the same bisect failure (the CPU eager-mode RMSNorm error), so this approach could not confirm or deny the buffer aliasing hypothesis.

### Observation from Test 5 Output
Multiple aliasing warnings appear during compilation of Test 5. These do not appear in Tests 2/3/4.

---

## What Has NOT Been Tried Yet

1. **Run Test 5 with `allow_buffer_reuse=False` end-to-end** (without trying to call cpu_block in eager mode in a bisect — just run the actual Test 5 with the flag set).

2. **Module-level output hooks** (`register_forward_hook`) on each submodule (attn1, attn2, ff) during the dev_block_compiled call, to capture what the NPU computes for each sub-operation without re-running them manually.

3. **Print the inductor-generated graph** for Test 5 (`TORCH_COMPILE_DEBUG=1` or `torch._dynamo.explain`) to see which buffers are aliased.

4. **Compare the conv_depth input** in Test 4 vs Test 5: in Test 4 the GLUMBConv input is constructed as `torch.randn(1, 64, 8, 8).to(memory_format=torch.channels_last)`. In Test 5 it comes from `unflatten+permute` which may produce a different stride pattern that interacts with buffer reuse.

---

## Next Steps (Priority Order)

### Step 1: Test with allow_buffer_reuse=False

```python
import torch._inductor.config as inductor_config
inductor_config.allow_buffer_reuse = False
import torch_openreg
# ... then run Test 5 as-is
```

If Test 5 passes with buffer reuse disabled → **buffer aliasing is the root cause** → need to identify which specific buffer is aliased and add `.clone()` or `.contiguous()` at the right place.

If still fails → aliasing is not the cause → investigate conv_depth codegen in context.

### Step 2: Add forward hooks for intermediate capture

```python
intermediates = {}
def make_hook(name):
    def hook(mod, inp, out):
        intermediates[name] = out.detach().cpu()
    return hook

dev_block.ff.register_forward_hook(make_hook("ff"))
dev_block.attn1.register_forward_hook(make_hook("attn1"))
dev_block.attn2.register_forward_hook(make_hook("attn2"))
```

Run cpu_block with the same hooks, then compare each `intermediates[name]`.

### Step 3: Investigate why cpu_block fails in eager mode in bisect scripts

Compare the model construction in Test 5 vs the bisect scripts. Check if there's a missing `.eval()`, different weight initialization, or an import-order side-effect from `import torch_openreg`.

---

## Key Code Locations

| What | Where |
|------|-------|
| Test 5 | `tests/SANA_Falqon/test_sana_falqon.py:484` |
| GLUMBConv.forward | `/opt/conda/.../sana_transformer.py:62` |
| SanaTransformerBlock.forward | `/opt/conda/.../sana_transformer.py:246` |
| Conv backward decomposition | `PyTorchSimFrontend/mlir/mlir_decomposition.py` |
| Conv wrapper 4D fix | `mlir_conv_common.py::outer_func_render` + `mlir_conv_{sb,mt,sbs}_template.py` |
