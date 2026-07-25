# Experiment Log: Conv Backward Blockers

**Date:** 2026-04-06 (session 2)
**Goal:** Implement `aten.convolution_backward` decomposition that runs on NPU

---

## Background

`tests/SANA_Falqon/test_sana_falqon.py --device npu --tests training_step` requires backpropagation through depthwise convolutions. PyTorchSim has no native `aten.convolution_backward` handler; GPU-only decompositions in PyTorch 2.11 return `NotImplemented` on NPU.

Session 1 implemented the decomposition and verified correctness on CPU. Session 2 ran it on NPU and hit two codegen blockers described here.

---

## Implementation Summary

Three functions added to `PyTorchSimFrontend/mlir/mlir_decomposition.py`:

```
_conv_grad_input(grad_output, weight, input_shape, padding, dilation, groups)
  → loops over Kh×Kw positions
  → for each position: patch = go_padded[:, :, ki:ki+H, kj:kj+W]
  → mm(patch.permute(0,2,3,1).reshape(-1, C_out), weight[..., Kh-1-ki, Kw-1-kj].contiguous())

_conv_backward_weight(input, grad_output, weight_shape, stride, padding, dilation, groups)
  → loops over Kh×Kw positions
  → for each position: advanced-index gather patch from padded input
  → mm(grad_output_flat, input_patch_flat.T)

decompose_convolution_backward(...)
  → registered via @register_decomposition(aten.convolution_backward.default)
  → dispatches to above two functions + simple sum for grad_bias
```

Key design decision: use REVERSED kernel index (`weight[:,:,Kh-1-ki,Kw-1-kj]`) instead of `weight.flip([2,3])` to avoid negative DMA strides (Spike exit code 255 from previous session).

---

## Blocker 1: Non-Contiguous Weight Slices → Spike Segfault

### What Happens

With `weight` in `channels_last` format (`[128, 64, 3, 3]`, strides `(576, 1, 192, 64)`):

```python
wg = weight[ds:de, :, ri, rj]   # shape [128, 64], strides (576, 1)
```

The slice is non-contiguous: outer stride is 576 (not 64). This goes directly into `torch.mm()` as the second argument.

### What the Codegen Produces

The MLIR template generates:

```mlir
#t_map2 = affine_map<(d0, d1) -> (576*d0 + d1)>
memref.dma_start %W[%apply1], %W_buffer[...] {dram_stride=[576, 1], sram_stride=[1, 128], ...}
```

In the LLVM IR, a sub-tile DMA loop variable (`%94`) multiplies the constant `73728 = 128 × 576` (= total weight elements) to compute DRAM offsets:

```llvm
%19 = llvm.mlir.constant(73728 : index) : i64
%115 = llvm.mul %94, %19 : i64   // sub-tile-loop-var × 73728
```

Even though `%94 = 0` in the single-tile case, the constant is embedded in the generated binary. When the DMA hardware computes destination scratchpad addresses, the formula produces virtual addresses like `0xd1428300` — **21 MB past the scratchpad base** (`0xd0000000`), which is beyond the mapped physical region. Spike raises:

```
User load segfault @ 0x00000000d1428300
[Spike] Command failed with exit code 255
```

### Key Evidence

File: `outputs/gz5hr4ttvyj/meta.txt`:
```
select_1=(1, torch.float32, torch.Size([128, 64]))   ← non-contiguous weight slice
```

File: `outputs/gz5hr4ttvyj/cgz...mlir`:
```mlir
// dram_stride=[576, 1] confirms non-contiguous DRAM stride in DMA
```

File: `outputs/gz5hr4ttvyj/cgz..._llvm.mlir`:
```llvm
%19 = llvm.mlir.constant(73728 : index) : i64   ← wrong large stride factor
```

---

## Blocker 2: Prologue Fusion + FloorDiv → Codegen Crash

### The Attempted Fix

Added `.contiguous()` to force a copy:

```python
wg = weight[ds:de, :, ri, rj].contiguous()
```

### What Happens

`.contiguous()` traces to `aten.clone`. Inductor's **prologue fusion** merges the clone op into the subsequent GEMM kernel to save memory bandwidth. In the fused kernel:

- The GEMM M-loop variable ranges 0–64 (representing flattened H×W = 8×8)
- To compute the source index into `patch` (shape `[1, 8, 8, 128]`), the fused kernel must split M back to (H, W): `H = M // 8`, `W = M % 8`
- These are `FloorDiv` and `Mod` sympy expressions

PyTorchSim's `mlir_codegen_backend.py::_index_expr` (lines 811–836) only handles **linear** index expressions:
- `sympy.Integer` (constant)
- `sympy.Symbol` (loop variable)
- `sympy.Mul(Integer, Symbol)` (scaled loop variable)

It cannot emit VPU code for `FloorDiv`. Line 836 raises:

```python
raise NotImplementedError("Not supporting format")
```

### Confirmed by Debug Log

Added temporary warning to `_index_expr`:

```
_index_expr else unsupported: arg=(d0//8) type=FloorDiv renamed=((d0//8)) - 1
```

The `(d0//8) - 1` expression comes from the fused GEMM prologue computing the H-dimension index from the flat M variable.

### Why Prologue Fusion Occurs

`mlir_scheduling.py::can_fuse_with_exceptions` returns `True` for clone→GEMM chains when `CONFIG_FUSION_PROLOGUE` is enabled. The scheduler has no special case to block fusion when the fused index would be non-linear.

---

## Root Cause Analysis

The fundamental problem: **`weight[:, :, ki, kj]` always produces a non-contiguous 2D matrix** regardless of the weight's memory format.

- NCHW (`strides (576, 9, 3, 1)`): slice has strides `(576, 9)` — inner stride 9 ≠ 1
- channels_last (`strides (576, 1, 192, 64)`): slice has strides `(576, 1)` — inner stride is 1 but outer stride 576 ≠ 64

In both cases, extracting a `[C_out, C_in]` matrix for a fixed `(ki, kj)` always has non-unit outer stride (= `C_in × Kh × Kw` or similar). **A physical copy is always required.**

The physical copy (`.contiguous()` → `aten.clone`) triggers prologue fusion, which requires non-linear index computation for the spatial patch reshaping.

---

## Options

### Option A — Block prologue fusion for non-linear cases

In `mlir_scheduling.py::can_fuse_with_exceptions`, detect when fusing a clone into a GEMM would create a non-linear prologue index and return `False`. The clone runs as a standalone elementwise kernel with linear index expressions. This is surgical but requires determining "non-linear" at scheduling time (before codegen).

### Option B — Extend transposed conv support

Express `grad_input` as `aten.convolution(grad_output_padded, weight_transposed, transposed=False, ...)` — a standard forward conv. This avoids manual loops and non-contiguous weight slices entirely. The PyTorchSim conv template already handles non-contiguous inputs natively (its DMA im2col is built for this). Currently blocked by `decompose_convolution` returning `NotImplemented` for non-standard configurations; would need extending the conv GEMM template to accept C_in/C_out transposed weight.

### Option C — Use conv_transpose2d natively

Extend `mlir_lowering.py` to handle `aten.convolution(transposed=True)`. This is the most principled fix but requires the most template work.

### Option D — Restructure decomposition to use bmm over all positions

Pre-gather the weight into `[Kh*Kw, C_out, C_in]` and the patches into `[Kh*Kw, M, C_out]` in a single batch operation, then use `torch.bmm`. Avoids the per-position loop entirely, but still needs a copy of the weight to make it contiguous.

---

## Pending

- Standard conv backward: blocked (Option A or B needed)
- Depthwise conv backward: Spike exit code 255, root cause unknown (separate issue)
- After both pass: run `test_sana_falqon.py --device npu --tests training_step`

## 2026-04-07 Update — Standard Conv Backward Passing

### Root Cause of Spike exit 255 (Blocker 2 addendum)

`F.pad` in `_conv_grad_input` and `_conv_backward_weight` is traced through by Inductor, producing clone kernels that read directly from the unpadded source tensor. The DMA address for early filter positions (ki=0,kj=0 with full_ph > 0) evaluates to a *negative* offset, crashing Spike.

`F.pad(...).clone()` did not help — Inductor still fuses through.

### Fix Applied

Replaced `F.pad(...)` with explicit `torch.cat` of zero-filled tensors along each padding dimension. Inductor materialises `cat` as a real contiguous DRAM buffer, so all DMA slice accesses are in-bounds.

Files changed: `PyTorchSimFrontend/mlir/mlir_decomposition.py`

### Result

- `[standard conv backward] PASSED` with Spike enabled (`pytorchsim_functional_mode: 1`)
- All three gradients (grad_input, grad_weight, grad_bias) numerically match CPU within rtol=1e-3

### Next Steps

- Depthwise conv backward (groups=64) — needs bmm restructuring to avoid 576 mm ops
