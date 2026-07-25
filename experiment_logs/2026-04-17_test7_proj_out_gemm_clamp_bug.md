# Experiment Log: Test 7 `transformer_forward` — GEMM N-Clamp Bug

**Date:** 2026-04-17 (session 6)
**Branch:** dit_training_real
**Test:** `python tests/SANA_Falqon/test_sana_falqon.py --device npu --tests transformer_forward`
**Result:** FIXED — max diff reduced from 1.37 to 5.96e-7

---

## The Problem

Test 7 (`SanaTransformer2DModel` full forward) failed on NPU with max abs diff ≈ 1.37
after the Test 5 (session 5) unflatten+permute fix landed. Individual components
(Tests 1–6) all passed.

NPU output pattern visibly showed the last 4 columns of each `[1, 4, 8, 8]`
output channel as a constant `≈ -0.0609` — essentially garbage.

---

## Root Cause

`Linear(64, 4)` used as `proj_out` at the end of the model produced wrong output
whenever out_features was a small non-power-of-8 value (here, 4).

The actual failure is in the GEMM tile selection:

`PyTorchSimFrontend/mlir/mlir_template.py::gemm_combination_mapping` pads small
dimensions to a vector-lane-aligned boundary:

```python
n_pad_factor = self.vector_lane if N > self.vector_lane else 8
N_padded = ((N + n_pad_factor - 1) // n_pad_factor) * n_pad_factor
```

So for `N=4`, `N_padded = 8`. The returned candidate has `tile_N = 8`.

An uncommitted local change in `mlir_gemm_template.py::select_tile` (session 3/4
work, intended to fix depthwise conv K=1) added this clamp right before tile
selection returned:

```python
if M > 0: TILE_M = min(TILE_M, M)
if N > 0: TILE_N = min(TILE_N, N)   # <-- clamps 8 back to 4 for N=4
if K > 0: TILE_K = min(TILE_K, K)
```

The N-clamp was the bug. The matmul's SRAM layout and DMA stride planning rely
on the 8-pad; clamping TILE_N back to the raw 4 leaves the SRAM buffer declared
`memref<64x4xf32, 1>` but the underlying vector-lane layout still computes with
the 8-wide accumulation pattern. The net effect:

- 32 of 64 output rows ([4–7, 12–15, 20–23, …, 60–63]) receive ONLY the bias
  (zero weight contribution) — an exact alternating pattern of 4-row blocks
  that matches the lane/row interleaving the 8-alignment was supposed to satisfy.
- The other 32 rows get a partial (wrong) matmul result.

---

## Debugging Trace

### Step 1 — bisect the full model forward

`tests/SANA_Falqon/debug_test7_probe.py` compiles stage-by-stage slices of the
model and compares each against CPU:

| Stage | Max diff | Status |
|-------|----------|--------|
| patch_embed | 2.4e-7 | PASS |
| block0 / block1 / blocks | 3.6e-7 … 4.8e-7 | PASS |
| norm_out | 1.7e-6 | PASS |
| **proj_out** | **1.23** | **FAIL** |

### Step 2 — minimal repro

`tests/SANA_Falqon/debug_test7_proj_out.py`:
```python
lin = nn.Linear(64, 4)
compiled(x_dev_1x64x64)   # FAIL, max diff 1.78
```

### Step 3 — shape sweep

`tests/SANA_Falqon/debug_test7_proj_out_variants.py`:

| M | in | out | max_diff | result |
|---|----|-----|----------|--------|
| 64 | 64 | 4 | 1.78 | FAIL |
| 64 | 64 | 8 | 4.8e-7 | PASS |
| 64 | 64 | 16 | 3.0e-7 | PASS |
| 32 | 64 | 4 | 1.47 | FAIL |
| 128 | 64 | 4 | 1.78 | FAIL |

Clear pattern: **failure triggers iff `out_features == 4`** (any small non-8-aligned N).

### Step 4 — row-pattern analysis

`debug_test7_detail.py` revealed the alternating 4-row bias-only pattern — half
the rows (every other 4-row block) had output exactly equal to the bias vector,
meaning the matmul contributed nothing for those rows. This pointed straight at
a lane-layout / N-padding mismatch.

### Step 5 — tile candidate inspection

`validation/gemm_candidates/gemm_64_64_4.txt` shows: `64 64 8` (tile_N=8).
So the candidate is already correctly 8-padded. That narrowed the bug to
`select_tile` clobbering the pad.

### Step 6 — git diff → the culprit

```diff
+            if M > 0: TILE_M = min(TILE_M, M)
+            if N > 0: TILE_N = min(TILE_N, N)
+            if K > 0: TILE_K = min(TILE_K, K)
```

Uncommitted local change in `mlir_gemm_template.py` (session 3/4 conv-backward
work). Clamping K to actual K is the real need (depthwise K=1 candidate comes
back as 8); clamping N and M was over-broad and broke every small-N Linear.

---

## Fix Applied

`PyTorchSimFrontend/mlir/mlir_gemm_template.py` ~line 341, in `select_tile`:

```python
# Keep only the K clamp.  M and N must retain the 8-pad computed in
# gemm_combination_mapping — clamping them drops alignment the SRAM / systolic
# layout relies on (e.g. Linear(64,4) produces wrong output unless TILE_N=8).
if K > 0: TILE_K = min(TILE_K, K)
```

---

## Regression Check

| Test | Status after fix |
|------|------------------|
| Test 1: falqon_linear | PASS |
| Test 2: linear_attention | PASS |
| Test 3: cross_attention | PASS |
| Test 4: mixffn | PASS |
| Test 5: transformer_block | PASS |
| Test 6: falqon_block | PASS |
| **Test 7: transformer_forward** | **PASS (5.96e-7)** |
| Test 8: training_step | Same pre-existing `B.grad` failure, conv backward runs w/o crash |

---

## Broader Implications

- Any GEMM / Linear where `out_features < 8` (or any non-8-aligned small N) would
  have silently produced wrong outputs under the clamped-select_tile regime.
- The pad-to-8 behavior in `gemm_combination_mapping` is load-bearing for the
  vector-lane layout; downstream code must not un-pad it.
- Depthwise conv (K=1) relies only on the K clamp. M and N never need clamping
  because the 8-pad is always a safe over-allocation (the corresponding DRAM
  buffer is contiguous and padded reads land in unused memory).

---

## Key Code Locations

| What | Where |
|------|-------|
| The clamp (fixed) | `PyTorchSimFrontend/mlir/mlir_gemm_template.py` ~line 341 |
| Tile padding origin | `PyTorchSimFrontend/mlir/mlir_template.py::gemm_combination_mapping` line 215 |
| Repro scripts | `tests/SANA_Falqon/debug_test7_*.py` |
| Candidate cache | `validation/gemm_candidates/gemm_M_K_N.txt` |
