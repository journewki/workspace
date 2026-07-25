# Experiment Log: PyTorch 2.11 Compatibility Fixes & Depthwise Conv Forward

**Date:** 2026-04-06  
**Branch:** `dit_training_real`  
**Goal:** Run `tests/SANA_Falqon/test_sana_falqon.py --device npu --tests mixffn` on NPU

---

## Background

The environment had been upgraded to PyTorch 2.11.0+cu130 and torchvision 0.23.0 since the previous session. Three PyTorch internal API changes silently broke the PyTorchSim frontend. None of these were upstream-visible errors; they only surfaced when actually trying to compile a model.

The target model is the SANA Diffusion Transformer (`SanaTransformer2DModel`) which uses a **GLUMBConv Mix-FFN** block containing:
- Two 1×1 pointwise convolutions (standard, `groups=1`)
- One 3×3 **depthwise** convolution (`groups=C=64`, kernel `[64,1,3,3]`, input `[1,64,8,8]`)

---

## Fix 1: PyTorchSimDevice rebuild

**Symptom:**
```
ImportError: libtorch_openreg.so: undefined symbol: _ZN3c104impl12PyObjectSlotD1Ev
```
`torch_openreg._C` could not load because `libtorch_openreg.so` was compiled against the old `libtorch`. After torchvision upgrade, the ABI changed.

**Fix:** Rebuilt the extension in-place:
```bash
cd /workspace/PyTorchSim/PyTorchSimDevice
pip install --no-build-isolation -e .
```

**File:** `PyTorchSimDevice/` (build artifacts only, no source change)

---

## Fix 2: `CUDATemplateCaller` removed from PyTorch 2.11

**File:** `PyTorchSimFrontend/mlir/mlir_template.py`

**Symptom:**
```
ModuleNotFoundError: No module named 'torch._inductor.codegen.cuda.cuda_kernel'
```
Triggered on any `import torch_openreg` because `mlir_template.py` imported `CUDATemplateCaller` from that module at import time.

**Root cause:** PyTorch 2.11 reorganized the inductor codegen internals. The `cuda_kernel` submodule no longer exists. `CUDATemplateCaller` itself is gone; the equivalent is now `CUTLASSTemplateCaller` in `torch._inductor.codegen.cutlass.kernel`.

**Why `CUDATemplateCaller` was used:** `MLIRTemplateCaller` inherited from it purely for convenience — it had the right constructor signature and stored the right attributes (`category`, `make_kernel_render`, `bmreq`, `supports_epilogue_fusion`, `template`, `info_kwargs`). No CUDA/CUTLASS behavior was actually needed. The real base class was always `ChoiceCaller`.

**Fix:** Changed `MLIRTemplateCaller` to inherit directly from `ChoiceCaller`. Manually stored the attributes in `__init__` (same pattern as `CUTLASSTemplateCaller`):

```python
# Before
class MLIRTemplateCaller(CUDATemplateCaller):
    def __init__(self, name, category, input_nodes, layout, make_kernel_render,
                 supports_epilogue_fusion, template, info_kwargs, description):
        bmreq = MLIRBenchmarkRequest(...)
        super().__init__(name, category, input_nodes, layout, make_kernel_render,
                         bmreq, supports_epilogue_fusion, template, info_kwargs, description)

# After
class MLIRTemplateCaller(ChoiceCaller):
    def __init__(self, name, category, input_nodes, layout, make_kernel_render,
                 supports_epilogue_fusion, template, info_kwargs, description):
        super().__init__(name, input_nodes, layout, description)
        self.category = category
        self.make_kernel_render = make_kernel_render
        self.bmreq = MLIRBenchmarkRequest(...)
        self.supports_epilogue_fusion = supports_epilogue_fusion
        self.template = template
        self.info_kwargs = info_kwargs
```

**Additional work:** `ChoiceCaller` has abstract methods that `CUDATemplateCaller` used to implement. Added:
- `output_node()` — creates a `MLIRTemplateBuffer` (new `TemplateBuffer` subclass) that carries `template` and `supports_epilogue_fusion` attributes needed by `MLIRScheduling`
- `hash_key()` — returns `self.name`
- `to_callable()` — raises `NotImplementedError` (not needed for NPU path)

**New class added:**
```python
class MLIRTemplateBuffer(TemplateBuffer):
    """TemplateBuffer subclass that carries MLIR-specific metadata used by MLIRScheduling."""
    def __init__(self, layout, inputs, make_kernel_render, template, supports_epilogue_fusion):
        super().__init__(layout=layout, inputs=inputs, make_kernel_render=make_kernel_render)
        self.template = template
        self.supports_epilogue_fusion = supports_epilogue_fusion
```

This is required because `MLIRScheduling` reads `template_node.node.template` and `template_node.node.supports_epilogue_fusion` from the buffer (not from the caller), and the base `TemplateBuffer` has no such attributes.

---

## Fix 3: `can_fuse` signature changed to 3 arguments

**File:** `PyTorchSimFrontend/mlir/mlir_scheduling.py`

**Symptom:**
```
TypeError: MLIRScheduling.can_fuse_with_exceptions() takes 3 positional arguments but 4 were given
```

**Root cause:** In PyTorch 2.11, the inductor scheduler's `can_fuse` method signature changed:
```python
# Old (PyTorch ≤ 2.8)
def can_fuse(self, node1, node2) -> bool: ...

# New (PyTorch 2.11)
def can_fuse(self, node1, node2, is_reorder_round: bool) -> bool: ...
```

`MLIRScheduling.__init__` monkey-patches `can_fuse_with_exceptions` onto `self.scheduler.can_fuse`. When the new scheduler called `can_fuse(node1, node2, is_reorder_round=False)`, Python dispatched to `can_fuse_with_exceptions(node1, node2)` which only accepted 2 positional arguments.

**Fix:** Added the new parameter with a default value, threaded it through to the original:

```python
# Before
def can_fuse_with_exceptions(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    if not extension_config.CONFIG_FUSION_PROLOGUE:
        return self.scheduler.can_fuse_origin(node1, node2)
    ...
    return self.scheduler.can_fuse_origin(node1, node2)

# After
def can_fuse_with_exceptions(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode,
                              is_reorder_round: bool = False) -> bool:
    if not extension_config.CONFIG_FUSION_PROLOGUE:
        return self.scheduler.can_fuse_origin(node1, node2, is_reorder_round)
    ...
    return self.scheduler.can_fuse_origin(node1, node2, is_reorder_round)
```

---

## Fix 4: `estimate_peak` attribute missing on wrapper codegen

**File:** `PyTorchSimFrontend/mlir/mlir_codegen_backend.py`

**Symptom:**
```
AttributeError: 'ExtensionWrapperCodegen' object has no attribute 'estimate_peak'
```
Traceback location: `wrapper.py:796` inside `AllocateLine.plan()` → called from `memory_plan_reuse()` → called from `ExtensionWrapperCodegen.generate()`.

**Root cause:** In PyTorch 2.11, `PythonWrapperCodegen.run_wrapper_ir_passes()` conditionally sets up `self.estimate_peak = EfficientPeakEstimate()` before calling `memory_plan_reuse()`. `ExtensionWrapperCodegen.generate()` calls `memory_plan_reuse()` directly (bypassing `run_wrapper_ir_passes`), so `estimate_peak` is never initialized.

The attribute is accessed inside `AllocateLine.plan()` at:
```python
# wrapper.py:796
if config.allow_buffer_reuse and key in state:
    ...
    self.wrapper.estimate_peak.update_peak_between(free_line, self)  # <- crashes here
```

**Fix:** Initialize `estimate_peak` at the top of `generate()`:

```python
def generate(self, is_inference):
    result = IndentedBuffer()
    with contextlib.ExitStack() as stack:
        stack.enter_context(self.wrapper_call.indent())
        from torch._inductor.codegen.wrapper import EfficientPeakEstimate  # added
        self.estimate_peak = EfficientPeakEstimate()                        # added
        self.memory_plan_reuse()
        ...
```

---

## Depthwise Convolution Forward — Detailed Execution Path

**Question:** Does the existing decomposition in `mlir_decomposition.py` already handle depthwise conv, or do we need a new template?

**Answer: Already works — no new template needed.**

---

### Stage 1: PyTorch Dynamo — op recognition

`torch.compile` traces the model with Dynamo. The 3×3 depthwise `nn.Conv2d(64, 64, 3, groups=64, padding=1)` call lowers to `aten.convolution.default` with:
```
input:   [1, 64, 8, 8]   (channels-last → stride [4096, 1, 512, 64] after require_channels_last)
weight:  [64, 1, 3, 3]
bias:    [64]
stride:  (1,1), padding: (1,1), dilation: (1,1), transposed: False, groups: 64
```

---

### Stage 2: Decomposition — `mlir_decomposition.py`

`decompose_convolution()` is registered as `@register_decomposition(aten.convolution.default)` and runs during Inductor's lowering pass, before any lowering handler fires.

**Routing logic** (`decompose_convolution`, lines 164–211):
1. Tries `_can_rewrite_pointwise_conv_on_1x1_spatial_to_linear` → **False** (spatial is 8×8, not 1×1)
2. `groups == 1` check → **False** (groups=64)
3. Computes `cin_pg = 64//64 = 1`, `cout_pg = 64//64 = 1` → **supported** path
4. Calls `_group_conv_cin1_cout1(input, weight, bias, stride=(1,1), padding=(1,1), dilation=(1,1), groups=64)`

**`_group_conv_cin1_cout1` expansion** (lines 86–136):

This function runs as **Python eager code inside Dynamo's tracing context**, so every operation it performs becomes an aten op in the Inductor IR graph. For a 3×3 kernel it unrolls to:

```
x_pad = F.pad(input, (1,1,1,1))               → aten.constant_pad_nd  → [1,64,10,10]

out   = zeros(1, 64, 8, 8)                    → aten.zeros

for ki in [0,1,2]:
  rows = arange(8)*1 + ki*1                   → aten.arange + aten.mul + aten.add   (e.g. [0..7], [1..8], [2..9])
  for kj in [0,1,2]:
    cols = arange(8)*1 + kj*1                 → aten.arange + aten.mul + aten.add
    sub  = x_pad[:, :, rows[:,None], cols[None,:]]
                                               → aten._unsafe_index   (advanced gather)
    wgk  = weight[:,0,ki,kj].reshape(1,g,1,1) → aten.select + aten.reshape
    out  = out + sub * wgk                     → aten.mul + aten.add

out = out + bias.reshape(1,64,1,1)            → aten.add
```

**Total aten ops produced** (for 3×3 kernel, stride=1, padding=1):
- 1× `aten.constant_pad_nd`
- 9× `aten._unsafe_index` (one per kernel position)
- 9× `aten.mul` (elementwise weight × slice)
- 9× `aten.add` (accumulate into `out`)
- 18× `aten.arange` + index arithmetic (gathered into constants at trace time)
- 1× `aten.add` for bias

These 47+ aten ops are what the Inductor graph sees — `aten.convolution.default` itself **does not appear** in the graph.

---

### Stage 3: Lowering — `mlir_lowering.py`

Each decomposed aten op is dispatched through the standard Inductor lowering table:

| Decomposed op | Inductor lowering | Result in IR |
|---------------|-------------------|--------------|
| `aten.constant_pad_nd` | Inductor built-in | `PaddingView` node |
| `aten._unsafe_index` | `custom_unsafe_index` (line 210) | `StorageBox` with indirect index |
| `aten.mul`, `aten.add` | Inductor built-in pointwise | `PointwiseKernel` nodes |
| `aten.arange` | Inductor built-in | Constant index tensors (folded at compile time for static shapes) |

`custom_unsafe_index` in `mlir_lowering.py` calls `x.realize()` then `index_impl(x, indices, check=False)`. The `realize()` forces the padded input to be materialized as a concrete buffer. The `index_impl` produces an indirect-indexed load node in the IR.

**Key flag:** `_unsafe_index` nodes are explicitly excluded from fusion by `MLIRScheduling.can_fuse_horizontal()` (line 103–104):
```python
if '_unsafe_index' in node1.get_nodes()[0].node.origins or \
   "_unsafe_index" in node2.get_nodes()[0].node.origins:
    return False
```
This prevents the gather from being fused with the subsequent multiply, which would require the indirect indexing to be expressed inside a fused MLIR kernel — not currently supported.

---

### Stage 4: Scheduling — `mlir_scheduling.py`

`MLIRScheduling` sees a flat sequence of non-template nodes:

```
[constant_pad] → [unsafe_index×9] → [mul×9] → [add×9] → [bias_add]
```

None of these are template nodes (no `MLIRGemmTemplate`, etc.). All go through `codegen_node()` (line 246), which dispatches to `MLIRKernel.codegen_nodes()` — the **pointwise/reduction codegen path**, not the template path.

The `mul` and `add` nodes can potentially fuse with each other (same iteration domain, no template boundary), but the `_unsafe_index` nodes are fusion-blocked as noted above. So in practice each `unsafe_index→mul→add` chain generates one or more separate kernel invocations.

---

### Stage 5: MLIR Code Generation — `mlir_codegen_backend.py`

Each non-template node produces a **vector MLIR kernel** via `MLIRKernel`. The key operations:

**For `aten.mul` / `aten.add` (elementwise):**
- `MLIRKernel.load()` (line 504): emits a `MVIN` (DMA load from DRAM → scratchpad) and a vector load from scratchpad into a RISC-V vector register
- `mlir_ops.py` `ExtensionOverrides.mul` / `add`: emits `arith.mulf` / `arith.addf` on `vector<Nxf32>`
- `MLIRKernel.store()` (line 556): emits a vector store to scratchpad then `MVOUT` (DMA store scratchpad → DRAM)

**For `aten._unsafe_index` (gather / indirect load):**
- `MLIRKernel.load()` detects `comptute_depedency=True` (indirect index via `convert_indirect_indexing`)
- Emits a `MVIN` with computed row/col offsets into a scratchpad gather buffer
- The actual vector read uses the indirect index expression to select the right elements

The MLIR output for a single `mul` + `add` looks like:
```mlir
func.func @extension_kernel_N(%arg0: memref<...>, %arg1: memref<...>, %arg2: memref<...>) {
  affine.for %i0 = 0 to 64 {
    affine.for %i1 = 0 to 8 {
      affine.for %i2 = 0 to 8 {
        // MVIN: load slice of x_pad from DRAM → spad
        // MVIN: load weight scalar from DRAM → spad
        // vector load from spad
        %v0 = vector.load %spad_x[...] : vector<Nxf32>
        %v1 = vector.load %spad_w[...] : vector<Nxf32>
        %v2 = arith.mulf %v0, %v1 : vector<Nxf32>
        // vector store → spad, then MVOUT to DRAM
        vector.store %v2, %spad_out[...]
      }
    }
  }
  return
}
```

Vector width `N` = `vpu_num_lanes` (default 128 for the SANA test config).

---

### Stage 6: MLIR Compilation → RISC-V

The MLIR source goes through `mlir_compile_command()` in `extension_codecache.py`:
- `-test-loop-padding` → align loops
- `-test-memref-to-gemmini` → convert `MVIN`/`MVOUT` ops to VCIX-encoded DMA instructions
- `-convert-vector-to-scf` + standard lowering passes → LLVM IR
- `llc -march=riscv64 -mattr=+v,+zvfh,+xsfvcp` → RISC-V object with vector instructions

The `arith.mulf` on `vector<128xf32>` lowers to `vfmul.vv` (RISC-V V extension vector FP multiply). The MVIN/MVOUT become VCIX custom coprocessor calls.

---

### Stage 7: Simulation

With `pytorchsim_functional_mode=False` (TLS mode):
- `gem5` runs the RISC-V binary for each kernel to measure cycle counts
- `TOGSim` receives the Tile-Operation Graph and runs a system-level simulation accounting for NoC + DRAM
- For 9 kernel positions × (pad + gather + mul + add) ≈ ~36 kernel invocations total

---

### Summary: What hardware unit executes depthwise conv

The depthwise conv **does NOT use the systolic array**. It uses the **VPU vector unit** exclusively:
- All arithmetic is `arith.mulf` / `arith.addf` on `vector<Nxf32>` → RISC-V `vfmul.vv` / `vfadd.vv`
- Memory is moved via DMA (MVIN/MVOUT) between DRAM and scratchpad SRAM
- The systolic array (`linalg.matmul`) is only used for GEMM-family ops (mm, addmm, bmm, conv with standard templates)

**Performance note:** For 3×3 depthwise conv on `[1,64,8,8]` (= 4608 multiply-accumulates per channel = 295,176 total), the VPU path is fine. For larger models with bigger spatial dimensions, a dedicated `MLIRConvDWTemplate` using the systolic array would be significantly faster.

---

**Verification test** (`/tmp/test_depthwise.py`):
```python
# Input: [1, 64, 8, 8], Weight: [64, 1, 3, 3], groups=64, stride=1, padding=1
result: PASSED  (max diff: 2.6e-08)
```

---

## End-to-End Test Result

```bash
$ python tests/SANA_Falqon/test_sana_falqon.py --device npu --tests mixffn

============================================================
[Test 4] SANA Mix-FFN (GLUMBConv)
============================================================
-----------------------------------------
|GLUMBConv (Mix-FFN) forward Test Passed|
-----------------------------------------
Max diff > 2.60770320892334e-08

============================================================
ALL SELECTED TESTS PASSED
============================================================
```

---

## What's Still Pending

**Conv backward** (`aten.convolution_backward`) for training tests:
- Needed by: `--tests training_step`, `flow_matching`, `all`
- Plan: Add `@register_decomposition(aten.convolution_backward.default)` to `mlir_decomposition.py`
  - `grad_input = aten.convolution(grad_output, weight, transposed=True, ...)`
  - `grad_weight`: correlation expressed as conv (flip weight dims, swap batch/channel roles)
  - `grad_bias = grad_output.sum(dim=[0,2,3])`
- Also need `transposed=True` handling in `decompose_convolution()` (currently returns `NotImplemented` for transposed)

---

## Files Changed

| File | Change |
|------|--------|
| `PyTorchSimFrontend/mlir/mlir_template.py` | Removed `CUDATemplateCaller` import; added `MLIRTemplateBuffer`; rewrote `MLIRTemplateCaller` to inherit `ChoiceCaller` |
| `PyTorchSimFrontend/mlir/mlir_scheduling.py` | Added `is_reorder_round` param to `can_fuse_with_exceptions` |
| `PyTorchSimFrontend/mlir/mlir_codegen_backend.py` | Initialize `self.estimate_peak` in `generate()` |
| `PyTorchSimDevice/` | Rebuild via `pip install --no-build-isolation -e .` (no source change) |
