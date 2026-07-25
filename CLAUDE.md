# CLAUDE.md
This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.


## Rules
For simple tasks such as web search, paper reading, code reading, call Sonnet as subagents.
For more complicated tasks such as planning, coding, and debugging, call Opus as subagents.
Only implement if you are 100% sure it will work. 



## What This Project Is

PyTorchSim is a cycle-accurate NPU (Neural Processing Unit) simulator. It integrates with PyTorch 2.x via a custom compiler backend, compiles DNN operations to RISC-V vector code using MLIR, and simulates execution on configurable NPU hardware.

## Running Tests

Tests live in `tests/`. Run individual tests directly:

```bash
python tests/test_matmul.py
python tests/test_mlp.py
python tests/test_transformer.py
python tests/test_scheduler.py
```

Key environment variables:
```bash
export TORCHSIM_DIR=/workspace/PyTorchSim
export TORCHSIM_DUMP_PATH=/tmp/torchinductor   # Output directory for compiled artifacts
export TORCHSIM_CONFIG=path/to/config.json      # NPU hardware config (see configs/)
export pytorchsim_functional_mode=False          # Skip Spike ISA verification (much faster)
export TORCHSIM_TLS_MODE=1                       # Use Tile-Level Simulation (faster than full ISA sim)
```

## Building

**Recommended**: Use the pre-built Docker container:
```bash
docker run -it --ipc=host --name torchsim -w /workspace/PyTorchSim ghcr.io/psal-postech/torchsim-ci:v1.0.1 bash
```

**TOGSim C++ simulator** (only needed if modifying C++ code):
```bash
cd TOGSim
mkdir -p build && cd build
conan install .. --build=missing
cmake ..
make -j$(nproc)
```

Full dependency builds (gem5, LLVM/MLIR, Spike) are handled by `scripts/build_from_source.sh` but are rarely needed.

## Architecture

The system has two major components:

### 1. PyTorchSimFrontend — Compiler Frontend (Python)

Integrates with PyTorch via `torch.compile()`. The custom `npu` device is registered via `torch.utils.rename_privateuse1_backend("npu")` in `PyTorchSimFrontend/extension_device.cpp`.

Pipeline: PyTorch model → MLIR code generation → RISC-V vector assembly → Tile-Operation Graph (TOG)

Key files:
- `PyTorchSimFrontend/extension_config.py` — loads config from env vars + JSON
- `PyTorchSimFrontend/extension_op.py` — operation dispatch table
- `PyTorchSimFrontend/mlir/mlir_codegen_backend.py` — main MLIR code generator (~3000 lines)
- `PyTorchSimFrontend/mlir/mlir_template.py` — per-op code templates (GEMM, Conv, elementwise)
- `PyTorchSimFrontend/mlir/mlir_scheduling.py` — loop scheduling and tiling

Three codegen mapping strategies (set via config): `heuristic` (default, GEMMINI-style), `autotune` (search-based), `external` (user-provided JSON).

### 2. TOGSim — Simulation Engine (C++)

Consumes the Tile-Operation Graph (ONNX format) from the compiler and runs cycle-accurate simulation.

Key files:
- `TOGSim/src/Simulator.cc` — main simulation loop
- `TOGSim/src/Core.cc` — per-core execution (systolic arrays + vector units + DMA)
- `TOGSim/include/TileGraphParser.h` — parses TOG ONNX into tile DAG
- `TOGSim/include/Cache.h`, `L2Cache.h` — memory hierarchy

Memory hierarchy: Scratchpad SRAM (per-core) → L2 Cache (optional) → HBM DRAM (Ramulator2).

Instruction types: `MOVIN`, `MOVOUT`, `COMP` (GEMM or vector), `BAR` (barrier).

### 3. Scheduler — Multi-Tenancy (Python)

`Scheduler/scheduler.py` implements request queuing and batching for multi-tenant serving. Key classes: `Request`, `SchedulerDNNModel`, `Scheduler`, `PyTorchSimRunner`.

### 4. Simulator — Python Wrapper

`Simulator/simulator.py` wraps the TOGSim C++ binary for use from Python.

### 5. AsmParser — TOG Generation

`AsmParser/tog_generator.py` generates the Tile-Operation Graph from compiled assembly.

## Configuration

Hardware configs are JSON files in `configs/`. Key fields:
```json
{
  "num_cores": 2,
  "vpu_num_lanes": 128,
  "dram_type": "ramulator2",
  "codegen_mapping_strategy": "heuristic",
  "codegen_compiler_optimization": "all"
}
```

## Usage Pattern

```python
from Scheduler.scheduler import PyTorchSimRunner

module = PyTorchSimRunner.setup_device()
device = module.custom_device()

model = MyModel().to(device)
compiled = torch.compile(model)
output = compiled(input_tensor)
```

## Commit Convention

Format: `[Component] Brief description`
- Example: `[Frontend] Fix minor typo in autotuning log`

Development happens on the `develop` branch; PRs target `develop`.

## Simulation Modes

- **Full ISA simulation**: Spike runs every RISC-V instruction (slow, for correctness)
- **Tile-Level Simulation (TLS)**: Uses pre-computed tile latencies from compiler analysis (fast, set `TORCHSIM_TLS_MODE=1`)
- **Functional mode**: Skips Spike entirely (`pytorchsim_functional_mode=False`)

`pytorchsim_functional_mode=False` (0) = Spike skipped, kernel outputs remain zero/uninitialised — use for fast compile-only checks.
`pytorchsim_functional_mode=True` (1) = Spike runs and writes results back to Python tensors — required for numerical correctness tests.

## Convolution Backward (Training Support)

`aten.convolution_backward` is implemented via a custom decomposition in `PyTorchSimFrontend/mlir/mlir_decomposition.py`. Key design notes:

- **F.pad is forbidden** in backward helper functions. Inductor traces through `F.pad`, producing DMA accesses at negative offsets → Spike exit 255. Use `torch.cat` of explicit zero tensors instead.
- **Weight slices are always non-contiguous.** `weight[:,:,ki,kj]` has outer stride `Cin*Kh*Kw`, not `Cin`. Always call `.contiguous()` after reshaping weight slices. Using `torch.bmm` with groups as the batch dim avoids per-group mm loops and keeps memory contiguous.
- **Inductor may pass 3D tensors to conv wrappers** via `reinterpret_tensor` buffer reuse. All three conv wrapper templates (`mlir_conv_{sb,mt,sbs}_template.py`) add `X = X.view(BATCH, I_C, I_H, I_W)` at the top.
- **Non-contiguous saved tensors in autograd.Function** → GEMM DMA OOB. Always call `.contiguous()` before `ctx.save_for_backward` on any tensor that is a slice with non-unit stride.

See `SESSION_CONTEXT.md` for current pass/fail status and `experiment_logs/` for detailed debugging history.
