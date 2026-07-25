# Experiment Log: Port SANA FALQON fixes to the INT8 + Rotation variant

**Date:** 2026-04-19 (session 8)
**Branch:** dit_training_real
**Test file:** `tests/SANA_FALQON_ROTATION/test_sana_falqon_int8.py`
**Result:** All 11 NPU tests pass.

---

## What this log covers

`test_sana_falqon_int8.py` is a fork of `test_sana_falqon.py` that swaps FP8
round-trip quantization for block-wise INT8 (exponent-based power-of-2 scales,
64×64 tiles) and adds Hadamard rotation to WGRAD. It is structurally a superset
of the original — same bottom-up block tests, plus two rotation-specific tests.

When we started this session the file had never been run on NPU against the
Session 5–7 fixes that landed in the original. Several fixes needed porting
and two new bugs specific to this variant turned up.

---

## Fixes ported verbatim from the original

### 1. Session 5 — `SanaTransformerBlock.forward` monkey-patch
The int8 file imports `SanaTransformerBlock` but did not install the patch
that forces `.contiguous()` after the ff-path `unflatten+permute`. Without it,
Inductor elides the channels_last view and the conv wrapper's
`.reshape(B,C,H,W)` produces a transposed NCHW buffer.

Added the full monkey-patch block right after the `diffusers` imports
(mirrors `test_sana_falqon.py:83`).

### 2. Session 7 — capture `trainable` AFTER `.to(device)`
Two functions captured `trainable = [p for p in model.parameters() if p.requires_grad]`
before `model = model.to(device)`. `.to()` creates fresh `Parameter` objects
when crossing device types, so the stale CPU refs never see a gradient. Fixed
in `run_falqon_training_step_test` and `run_falqon_training_step_rotation_test`.

---

## New fixes specific to the INT8 variant

### 3. `get_device("npu")` used a non-existent import
```python
from Scheduler.scheduler import PyTorchSimRunner   # doesn't exist
PyTorchSimRunner.setup_device()
```
Replaced with the working shim used throughout the repo:
```python
import torch_openreg
torch.compiler.is_compiling = lambda: True
```

### 4. Training loops ran the model eagerly
`run_falqon_training_step_test`, `run_falqon_flow_matching_test`, and
`run_falqon_training_step_rotation_test` called `model(...)` directly. On NPU
this hits `convolution_overrideable not implemented` since eager conv is not
supported. Wrapped each in `torch.compile(model, dynamic=False)` to match the
original.

### 5. `Int8FalqonMatmul.forward` saved a non-contiguous `A_out`
This is a regression of the Session 3 "FalqonMatmul non-contiguous fix" that
never made it into this fork.

The single-matmul pattern produces:
```python
res = input_2d @ weight.t()          # [M, out+rank]
A_out = res[:, out_features:]        # [M, rank], stride [out+rank, 1]
```
`A_out` is a column-suffix view — logically `[M, rank]` but its physical
stride is `[out+rank, 1]`, so `A_out.is_contiguous()` is False.

The int8 version saved it as-is on the no-rotation path:
```python
if hadamard_matrix is not None and ...:
    A_out_save = groupwise_rotate(A_out.T, hadamard_matrix).T.contiguous()
else:
    A_out_save = A_out        # <-- stale from Session 3 fix
ctx.save_for_backward(weight[:out_features, :], A_out_save)
```

In the generated backward kernel (mlir_kernel_57 in a test run) this saved
tensor shows up as `slice_53 [64, 4] stride [68, 1]` inside a
`memref<256xf32>`. The DMA plan derived from the logical size (256 elements)
doesn't match the physical access pattern (stride 68 reaches element 4291).
Spike trips `UNKNOWN_ERROR` when the GEMM's weight-DMA reads past the declared
memref.

Fix (matches `test_sana_falqon.py` Session 3 pattern):
```python
A_out_save = A_out.contiguous()
ctx.save_for_backward(weight[:out_features, :].contiguous(), A_out_save)
```

---

## Why this was subtle — the Session 6 GEMM padding hides the stride mismatch

Our Session 6 fix keeps `TILE_N` at the padded 8 (not raw 4) to keep the
matmul's SRAM layout valid. The tile selector sees `N=4 → TILE_N=8` and emits
a kernel that reads 8 columns per DMA — this is correct when the DRAM buffer
is truly contiguous (physical row width == 4, and reading 8 just walks into
the next row's first 4 cols of a padded over-allocation). But when the DRAM
buffer is a **non-contiguous column-suffix view** (physical row width is
`out+rank` = 68, not 4), the "read 8 cols" walks into uninitialized storage
and the memref declaration no longer matches the stride.

So: Session 6 fixed the tile-selection bug for contiguous small-N GEMMs;
Session 3's `.contiguous()` rule is still required for non-contiguous saved
tensors. Both are necessary and neither is sufficient.

---

## Result

Full suite on NPU (`python tests/SANA_FALQON_ROTATION/test_sana_falqon_int8.py --device npu --tests <T>`):

| Test | Result |
|------|--------|
| falqon_linear (fwd + bwd) | PASS |
| linear_attention | PASS (max diff 8.2e-8) |
| cross_attention | PASS (max diff 8.9e-8) |
| mixffn | PASS (max diff 3.4e-8) |
| transformer_block | PASS (max diff 4.8e-7) |
| falqon_block | PASS (max diff 6.0e-7) |
| transformer_forward | PASS (max diff 7.2e-7) |
| training_step | PASS, loss 2.226 → 2.206 |
| flow_matching (5 steps) | PASS |
| wgrad_rotation | PASS |
| training_step_rotation | PASS |

---

## Takeaway

When forking a test file that exercises an experimental NPU path, port not
just the obvious structural fixes but the subtle correctness shims hidden in
autograd custom Functions — specifically:
- `.contiguous()` on any tensor handed to `ctx.save_for_backward` that is a
  suffix / stride-preserving view (not a prefix),
- `.contiguous()` on weight slices that *might* be contiguous today but often
  aren't in compiled-autograd scenarios.

Also: if a new test skips `torch.compile`, NPU eager falls through to ops
that have no implementation. "Wrap in compile" is table stakes for any
forward-only or training-loop NPU test.

---

## Key Code Locations

| What | Where |
|------|-------|
| Monkey-patch (ported) | `tests/SANA_FALQON_ROTATION/test_sana_falqon_int8.py` ~line 46 |
| trainable ordering (fixed) | same file, `run_falqon_training_step_test` ~line 957 and `run_falqon_training_step_rotation_test` ~line 1300 |
| `get_device` (fixed) | same file, ~line 1427 |
| `torch.compile` wrap (added) | three training functions in same file |
| `ctx.save_for_backward` (fixed) | `Int8FalqonMatmul.forward` ~line 439 |
