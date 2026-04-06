# Session Context — Conv Backward Debugging

Saved 2026-04-06 (session 2). Read this at the start of a new session to resume work.

---

## Environment (all working)

```bash
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTORCHSIM_ROOT_PATH=/workspace/PyTorchSim
export PATH=/usr/local/cuda-12.1/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.1
```

- PyTorch 2.11.0+cu130, torchvision 0.23.0
- `import torch_openreg` works
- `python tests/SANA_Falqon/test_sana_falqon.py --device npu --tests mixffn` → **PASSES**

---

## What Was Done This Session

### Conv backward decomposition (in `PyTorchSimFrontend/mlir/mlir_decomposition.py`)

Added three functions:
- `_conv_grad_input()` — grad_input via reversed kernel index (no flip, no negative strides)
- `_conv_backward_weight()` — grad_weight via gather+mm
- `decompose_convolution_backward()` — registered decomposition (pops existing GPU-only one)

Verified correct on CPU for groups=1, depthwise (groups=64), stride=2, groups=4.

### Debugging: Two Blockers Found

**Blocker 1 (Standard conv, groups=1): Spike exit code 255**

Root cause: `weight[ds:de, :, ri, rj]` with channels_last layout gives strides `(576, 1)` instead of `(cin_per_g, 1)`. The MLIR DMA MVIN uses `dram_stride=[576, 1]`. In the LLVM IR, a sub-tile loop variable multiplies `73728` (= `128×576`), generating scratchpad addresses ~21 MB past base → unmapped → Spike crashes.

Confirmed by reading `outputs/gz5hr4ttvyj/cgz...mlir` and LLVM IR.

**Blocker 2 (Standard conv after adding `.contiguous()`): `InductorError: Not supporting format`**

Root cause: `.contiguous()` → `aten.clone`. Inductor's prologue fusion merges the clone into the GEMM kernel. In the fused kernel, the M loop variable (0–64, representing H×W=8×8) must be split back to (H, W) via `M//8` and `M%8`. These are `FloorDiv`/`Mod` sympy nodes. PyTorchSim's `_index_expr` in `mlir_codegen_backend.py` only handles linear expressions (Integer, Symbol, Mul(Integer,Symbol)) — raises `NotImplementedError("Not supporting format")` at line 836.

Debug output confirmed:
```
_index_expr else unsupported: arg=(d0//8) type=FloorDiv renamed=((d0//8)) - 1
```

**Blocker 3 (Depthwise, groups=64): Spike exit code 255**

Not yet investigated; standard conv fails first in compilation so depthwise root cause is unknown.

---

## Current Code State

The following changes are on disk but NOT yet passing:

| File | Change |
|------|--------|
| `mlir_decomposition.py` lines ~215–400 | `_conv_grad_input`, `_conv_backward_weight`, `decompose_convolution_backward` |
| `mlir_codegen_backend.py` lines 831–836 | Temporary debug WARNING logs added (should be cleaned up) |
| `mlir_decomposition.py` lines 258, 315–317 | `.contiguous()` calls added — currently ACTIVE, cause Blocker 2 |

### Clean up before proceeding

Remove the temporary debug warnings from `mlir_codegen_backend.py` (lines 831–836 area). The `.contiguous()` calls in the decomposition need to be replaced by a working strategy.

---

## Options Going Forward (pick one)

### Option A — Block prologue fusion for non-linear cases (surgical)
In `mlir_scheduling.py::can_fuse_with_exceptions`, prevent fusing a clone/copy op into the GEMM prologue when the fused index would be non-linear (i.e., source tensor is a non-contiguous spatial patch). This keeps the clone as a standalone elementwise kernel, which only has linear indices.

### Option B — Extend transposed conv support (architecturally clean)
`decompose_convolution_backward` could call `aten.convolution(transposed=True)` for grad_input. Currently `decompose_convolution` returns `NotImplemented` for transposed=True. Extending the conv template to handle transposed conv would let grad_input be expressed as a single native conv op — no manual loops, no patch slicing, no non-contiguous issues.

### Option C — Pre-flatten weight to avoid per-position slices
Compute `weight_flat = weight.permute(0,2,3,1).reshape(C_out, Kh*Kw, cin_per_g)` (this IS contiguous since channels_last NHWC permute is the natural layout). Then extract `weight_flat[:, ki*Kw+kj, :]` — shape `[C_out, cin_per_g]` with strides `(Kh*Kw*cin_per_g, 1)`. This is STILL non-contiguous. So this alone doesn't help.

### Recommended: Option A first, then Option B if needed
Block the prologue fusion for clone→GEMM chains. This avoids the FloorDiv, and the standalone clone only has linear index expressions which `_index_expr` can handle.

---

## Test Script (recreate at /tmp/test_conv_backward.py if needed)

```python
import torch_openreg
import torch

device = torch.device("npu:0")

def test_conv_backward(groups=1, label="standard"):
    torch.manual_seed(0)
    x = torch.randn(1, 64, 8, 8, requires_grad=True)
    w = torch.randn(64 if groups==64 else 128, 64//groups, 3, 3, requires_grad=True)
    b = torch.randn(64 if groups==64 else 128, requires_grad=True)

    def fn(x, w, b):
        return torch.convolution(x, w, b, (1,1), (1,1), (1,1), False, (0,0), groups)

    x_npu = x.detach().to(device=device, memory_format=torch.channels_last).requires_grad_(True)
    w_npu = w.detach().to(device=device, memory_format=torch.channels_last).requires_grad_(True)
    b_npu = b.detach().to(device=device).requires_grad_(True)

    opt_fn = torch.compile(dynamic=False)(fn)
    out_npu = opt_fn(x_npu, w_npu, b_npu)
    loss_npu = out_npu.sum()
    loss_npu.backward()

    x_cpu = x.detach().to("cpu", memory_format=torch.channels_last).requires_grad_(True)
    w_cpu = w.detach().to("cpu", memory_format=torch.channels_last).requires_grad_(True)
    b_cpu = b.detach().to("cpu").requires_grad_(True)
    out_cpu = fn(x_cpu, w_cpu, b_cpu)
    out_cpu.sum().backward()

    ok = (torch.allclose(x_npu.grad.cpu(), x_cpu.grad, rtol=1e-3, atol=1e-3) and
          torch.allclose(w_npu.grad.cpu(), w_cpu.grad, rtol=1e-3, atol=1e-3) and
          torch.allclose(b_npu.grad.cpu(), b_cpu.grad, rtol=1e-3, atol=1e-3))
    print(f"[{label}] {'PASSED' if ok else 'FAILED'}")

import traceback
for groups, label in [(1, "standard conv backward"), (64, "depthwise conv backward")]:
    try:
        test_conv_backward(groups, label)
    except Exception as e:
        print(f"[{label}] ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()
```

Run with:
```bash
rm -rf /tmp/torchinductor_root
export pytorchsim_functional_mode=False
PYTHONPATH=/workspace/PyTorchSim python /tmp/test_conv_backward.py 2>&1
```

---

## Key Code Locations

| What | Where |
|------|-------|
| Conv backward decomposition | `PyTorchSimFrontend/mlir/mlir_decomposition.py` lines ~215–400 |
| `_index_expr` (failing) | `mlir_codegen_backend.py` lines 795–842 |
| Prologue fusion gate | `mlir_scheduling.py::can_fuse_with_exceptions` |
| `decompose_convolution` (transposed=False only) | `mlir_decomposition.py` lines ~170–210 |
| Debug warnings (to remove) | `mlir_codegen_backend.py` lines ~831–838 |
| SANA test | `tests/SANA_Falqon/test_sana_falqon.py` |
| Experiment log (session 2) | `experiment_logs/2026-04-06_conv_backward_blockers.md` |
