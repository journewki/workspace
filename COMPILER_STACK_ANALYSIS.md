# PyTorchSim Compiler Stack Analysis

Reference document for understanding the full compiler and simulation pipeline.
Intended for use when adding new operations that require compiler-level or ISA-level changes.

---

## End-to-End Flow Overview

```
PyTorch Model (torch.compile)
    |
    v
[1] PyTorch Inductor: Decompose & lower aten ops
    |  Files: mlir_decomposition.py, mlir_lowering.py
    v
[2] MLIR Code Generation: Generate MLIR IR from Inductor graph
    |  Files: mlir_codegen_backend.py, mlir_ops.py, mlir_scheduling.py
    v
[3] Template Rendering: Produce tiled MLIR kernels for compute-heavy ops
    |  Files: mlir_template.py, mlir_gemm_template.py, etc.
    v
[4] MLIR Lowering Passes (mlir-opt): Custom passes + standard LLVM lowering
    |  File: extension_codecache.py (mlir_compile_command)
    v
[5] LLVM IR Generation (mlir-translate)
    v
[6] RISC-V Code Generation (llc): Target riscv64 with vector extensions
    v
[7] Binary Linking (riscv64-unknown-elf-gcc)
    v
[8] Simulation: Spike (functional) / gem5 (timing) / TOGSim (system)
    Files: Simulator/simulator.py, extension_codecache.py
```

---

## Stage 1: Decomposition and Lowering Registration

### mlir_decomposition.py

Registers PyTorch decomposition rules that rewrite complex aten ops into simpler ones before they reach the Inductor graph:

- `@register_decomposition(aten.convolution.default)`: Rewrites pointwise 1x1 convolutions on 1x1 spatial as `aten.mm`
- `@register_decomposition(aten._native_multi_head_attention.default)`: Decomposes MHA into matmuls + softmax

### mlir_lowering.py

Registers lowering handlers that map aten operations to MLIR template-based kernels. This is the **primary file to modify when adding a new operation**.

**Currently registered lowerings (line 306-317):**

| aten op | Lowering function | Template class |
|---------|-------------------|----------------|
| `aten.mm` | `tuned_mm` | `MLIRGemmTemplate` |
| `aten.addmm` | `tuned_addmm` | `MLIRGemmTemplate` |
| `aten.bmm` | `tuned_bmm` | `MLIRBMMTemplate` |
| `aten.convolution` | `convolution` | `MLIRConvTemplate` / `MLIRConvSingleBatchTemplate` / `MLIRConvSingleBatchStridedTemplate` / `MLIRConvMultiTileTemplate` |
| `aten._sparse_addmm` | `sparse_addmm` | External kernel (STONNE) |
| `aten._unsafe_index` | `custom_unsafe_index` | Pointwise (no template) |
| `aten.cat` | `custom_cat_default` | `MLIRCatTemplate` |
| `aten.sort` | `custom_sort_default` | `MLIRSortTemplate` / `MLIRStableSortTemplate` |
| `aten.max_pool2d_with_indices` | `custom_maxpool` | `MLIRMaxPoolTemplate` (gated by `CONFIG_USE_TIMING_POOLING`) |
| `aten._scaled_dot_product_fused_attention_overrideable` | `tuned_flash_sdpa` | `MLIRFlashSDPATemplate` |

**Convolution strategy selection** (mlir_lowering.py:141-148):
- `BATCH==1, stride==1` -> `MLIRConvSingleBatchTemplate`
- `BATCH==1, stride!=1` -> `MLIRConvSingleBatchStridedTemplate`
- `I_C < vpu_num_lanes/8` -> `MLIRConvMultiTileTemplate`
- Otherwise -> `MLIRConvTemplate`

**How to register a new lowering:**
```python
# 1. Write lowering function
def tuned_new_op(input, param1, ...):
    layout = compute_output_layout(input, ...)
    mlir_template = MLIRNewOpTemplate([input], layout, param1=param1, ...)
    return mlir_template.generate().output_node()

# 2. Register with aten
lowerings.update({
    getattr(aten.new_op, overload): tuned_new_op
    for overload in aten.new_op.overloads()
})
```

---

## Stage 2: Elementwise Operation Overrides

### mlir_ops.py — ExtensionOverrides class

Handles pointwise/elementwise operations that don't need custom templates. These are codegen'd inline within loop nests by `mlir_codegen_backend.py`.

**Implemented operations:**

| Category | Operations |
|----------|------------|
| **Arithmetic** | `add`, `sub`, `mul`, `truediv`, `floordiv`, `truncdiv`, `mod`, `remainder`, `pow`, `fma`, `neg`, `reciprocal`, `abs`, `square` |
| **Math** | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sqrt`, `rsqrt`, `erf`, `sigmoid` |
| **Trigonometric** | `sin`, `cos`, `tan`, `tanh` |
| **Rounding** | `floor`, `ceil`, `trunc`, `round` |
| **Comparison** | `eq`, `ne`, `lt`, `gt`, `le`, `ge`, `minimum`, `maximum` |
| **Logical** | `logical_and`, `logical_or`, `logical_xor`, `logical_not` |
| **Bitwise** | `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `bitwise_left_shift`, `bitwise_right_shift` |
| **Selection** | `where`, `masked`, `relu` |
| **Type** | `to_dtype`, `to_dtype_bitcast`, `constant`, `broadcast`, `identity` |
| **Special** | `sign`, `fmod`, `isinf`, `isnan`, `extractelement`, `alloc`, `step`, `index_cast`, `shape_cast` |

**Not implemented (raise NotImplementedError):**
`rand`, `randn`, `randint64`, `lgamma`, `cosh`, `sinh`, `acos`, `acosh`, `asin`, `asinh`, `atan`, `atan2`, `atanh`, `copysign`, `erfc`, `erfinv`, `frexp`, `hypot`, `nextafter`

**Key patterns for elementwise ops:**
- Scalar operations are broadcast to `vector<4xf32>` internally (Spike doesn't support scalar float ops)
- Transcendental functions (`exp`, `sin`, etc.) auto-cast to `f32` then cast back
- `binary_elementwise_common()` handles broadcasting and type promotion automatically

**To add a new elementwise operation:**
```python
@staticmethod
def new_op(operand, *args, **kwargs):
    src_size, dtype = V.kernel.var_info[operand]
    shape = f"vector<{src_size}x{dtype}>"
    return format_mlir_op(f'math.new_op %{operand}', shape, **kwargs), [src_size, dtype]
```

---

## Stage 3: Template-Based Code Generation

### mlir_template.py — Base infrastructure

**Class hierarchy:**
```
common.Kernel (PyTorch Inductor)
  -> BaseMLIRKernel
       -> MLIRKernel (pointwise/reduction ops)
            -> MLIRTemplateKernel (template-based compute ops)

MLIRTemplate (abstract)
  -> MLIRGemmTemplate
  -> MLIRBMMTemplate
  -> MLIRConvTemplate, MLIRConvMultiTileTemplate, MLIRConvSingleBatchTemplate, MLIRConvSingleBatchStridedTemplate
  -> MLIRMaxPoolTemplate
  -> MLIRCatTemplate
  -> MLIRSortTemplate, MLIRStableSortTemplate
  -> MLIRFlashSDPATemplate
```

**Template capabilities (flags on each class):**
- `support_epilogue_fusion`: Can fuse pointwise ops after this template (e.g., activation after GEMM)
- `support_reduction_fusion`: Can fuse reductions after this template
- `support_prologue_fusion`: Can fuse pointwise ops before this template (e.g., normalization before GEMM)

**Tile descriptors** (`MLIRMultiDimTile`):
- `_tile_size`: Actual tile dimensions
- `_tile_stride`: Memory strides
- `vmap.vlane_split_axis`: Which dimension to split across vector lanes
- `vmap.vlane_stride`: Elements per lane per iteration
- `vmap.vector_lane`: Total vector lanes

**SRAM buffer management:**
- `def_sram_buffer("name", tile_desc)`: Declares scratchpad buffers
- `def_dma_op("MVIN"/"MVOUT", name, indices, tile_desc)`: Generates DMA load/store

**DMA type encoding** (DMA_TYPE dict in extension_codecache.py):
- `MVIN1` (type 2): Input data load
- `MVIN2` (type 1): Weight load
- `MVIN3` (type 14): Bias load
- `MVOUT1` (type 3): Output store

### mlir_gemm_template.py — Example template

The GEMM template illustrates the standard pattern:

```
func.func @KERNEL_NAME(X, W, Bias, Y) {
  // Declare SRAM buffers for X, W, Y tiles
  affine.for %m = 0 to M step TILE_M {        // outer_loop, subtile_loop="m"
    affine.for %n = 0 to N step TILE_N {      // outer_loop, subtile_loop="n"
      // DMA load bias (or zero-init output buffer)
      affine.for %k = 0 to K step TILE_K {    // accumulation_loop, subtile_loop="k"
        // DMA load X tile, W tile (or prologue fusion)
        linalg.matmul ins(X_buf, W_buf) outs(Y_buf)
      }
      // DMA store output (or epilogue fusion)
    }
  }
  return
}
```

**To create a new template:**
1. Create `mlir_newop_template.py`
2. Define Jinja2 template string with MLIR IR
3. Subclass `MLIRTemplate`
4. Implement `render()`: extract dimensions, select tiles, populate template variables
5. Implement tile selection logic (heuristic or autotune)

---

## Stage 4: Kernel Scheduling and Fusion

### mlir_scheduling.py

Decides which operations get fused into a single kernel.

**Fusion cases:**

| Case | Pattern | Condition |
|------|---------|-----------|
| 0 | Reduction + Reduction | Same iteration domain, no data dependency |
| 1 | Template + Pointwise epilogue | Pointwise depends on template output |
| 2 | Template + Reduction epilogue | Reduction reduces all but one dim |
| 3 | Pointwise prologue + Template | Pointwise output is unmodified template input |

**Codegen methods:**
- `codegen_node()`: Non-template kernel (pointwise/reduction within loops)
- `codegen_template()`: Template kernel with optional fusion

---

## Stage 5: MLIR Compilation Passes

### extension_codecache.py — mlir_compile_command()

The MLIR source is lowered through these passes (in order):

```
mlir-opt \
  -test-loop-padding                         # Pad loops for alignment
  -dma-fine-grained='systolic-array-size=N'  # Break DMA into fine-grained ops
  -global-idx='vlen=V'                       # Compute global indices
  -test-pytorchsim-to-vcix='...'             # Convert to VCIX custom instructions
  -test-memref-to-gemmini='vectorlane=N'     # Convert memref ops to Gemmini ISA
  -convert-linalg-to-loops                   # Linalg -> SCF loops
  -convert-vector-to-scf='full-unroll'       # Vector -> SCF
  -lower-affine                              # Affine -> standard
  -finalize-memref-to-llvm                   # Memref -> LLVM
  -lower-vector-multi-reduction              # Multi-reduction lowering
  -convert-vector-to-llvm                    # Vector -> LLVM
  -convert-arith-to-llvm                     # Arithmetic -> LLVM
  -convert-math-to-llvm                      # Math -> LLVM
  -convert-scf-to-cf                         # SCF -> control flow
  -convert-cf-to-llvm                        # CF -> LLVM
  -convert-func-to-llvm                      # Function sigs -> LLVM
  -convert-index-to-llvm                     # Index type -> LLVM
  -reconcile-unrealized-casts                # Clean up
```

**Custom passes (implemented in LLVM/MLIR C++):**
- `-test-loop-padding`: Loop padding for alignment; `timing_mode=1` for TOG generation
- `-dma-fine-grained`: Splits DMA into per-lane operations
- `-global-idx`: Computes global tensor indices from loop iterators
- `-test-pytorchsim-to-vcix`: Converts custom operations to VCIX (Vector Custom Instruction eXtension) encoding
- `-test-memref-to-gemmini`: Converts memory operations to Gemmini-style DMA instructions
- `-test-tile-operation-graph`: (timing mode only) Generates TOG from tiled loops

**These custom passes live in the LLVM/MLIR build** at `/workspace/llvm-project/`. If you add a new operation that needs a new DMA pattern or compute instruction, you may need to modify these passes.

### Timing mode differences

For timing simulation (`mlir_gem5_compile_command`), additional flags are used:
- `-test-loop-padding='timing_mode=1'`
- `-test-tile-operation-graph='vectorlane=N tls_mode=M'` (generates TOG)
- `-test-memref-to-gemmini="vectorlane=N timing=1"`

---

## Stage 6: RISC-V Code Generation

### llc invocation

```bash
llc -relocation-model=pic -march=riscv64 -O3 --stack-size-section \
    -mattr=+m,+f,+d,+a,+c,+v,+zvfh,+xsfvcp,zvl256b \
    -filetype=obj -O2 kernel.ll -o kernel.o
```

**ISA extensions:**
| Extension | Purpose |
|-----------|---------|
| `+m` | Integer multiply/divide |
| `+f,+d` | Single/double-precision FP |
| `+a` | Atomic operations |
| `+c` | Compressed instructions |
| `+v` | RISC-V Vector extension |
| `+zvfh` | Vector half-precision FP |
| `+xsfvcp` | **Custom extension: VCIX (Vector Custom Instruction eXtension)** — encodes DMA and systolic array ops |
| `zvl256b` | Vector length = 256 bits |

**The VCIX extension (`xsfvcp`)** is how PyTorchSim encodes hardware-specific operations:
- DMA load/store (MVIN/MVOUT) instructions
- Systolic array GEMM operations
- These are encoded as custom coprocessor calls via VCIX

---

## Stage 7: Binary Linking

### mlir_caller_codegen.py

Generates a C wrapper that:
1. Declares the MLIR kernel as an external function
2. Sets up input/output buffer pointers from file paths or raw addresses
3. Calls the kernel function
4. Writes output tensors back to files

Two wrapper variants:
- **Validation wrapper** (functional mode): Loads/stores tensors from files via Spike
- **Cycle wrapper** (timing mode): Minimal wrapper for gem5 cycle measurement

Compiled with:
```bash
riscv64-unknown-elf-gcc -march=rv64gcv -c wrapper.c -o wrapper.o
riscv64-unknown-elf-gcc wrapper.o kernel.o -o binary -lm
```

---

## Stage 8: Simulation

### FunctionalSimulator (Spike)

**Purpose:** Correctness validation

**Invocation** (simulator.py:121-177):
```bash
spike --isa rv64gcv_zfh --varch=vlen:256,elen:64 \
    --vectorlane-size=N \
    -m0x80000000:0x4000000000,0xSPAD_PADDR:0xSPAD_SIZE \
    --scratchpad-base-paddr=PADDR --scratchpad-base-vaddr=VADDR \
    --scratchpad-size=SIZE --kernel-addr=START:END \
    --base-path=RUNTIME_PATH \
    /workspace/riscv-pk/build/pk BINARY ARGS
```

**Custom Spike features** (in `/workspace/riscv-isa-sim/customext/`):
- Custom scratchpad memory region (separate from main memory)
- Per-lane scratchpad partitioning
- Custom error codes: 200 (invalid SPAD access), 201 (stack overflow)

**Data flow:**
1. Input tensors dumped as `.raw` files
2. Spike executes RISC-V binary (reads inputs from scratchpad, writes outputs)
3. Output tensors loaded back as PyTorch tensors

### CycleSimulator (gem5)

**Purpose:** Cycle-accurate timing for TOG generation

**Invocation** (simulator.py:198-220):
```bash
/workspace/gem5/build/RISCV/gem5.opt -r --stdout-file=sto.log \
    -d OUTPUT_DIR \
    /workspace/PyTorchSim/gem5_script/script_systolic.py \
    -c BINARY --vlane N
```

**Custom gem5 hardware** (gem5_script/vpu_config.py):
- `RiscvVPU`: Custom CPU with 8-core vector execution
- `SystolicArray`: Configurable MatMul functional unit
- `SpecialFunctionUnit`: Custom vector ops (Vexp, Verf, Vtanh, Vsin, Vcos)
- `MinorVecAdder/Multiplier/Divider`: Vector ALU units

**Output:** `stats.txt` with cycle counts per instruction region

### TOG Generation (AsmParser/tog_generator.py)

Takes gem5 output and produces a Tile Operation Graph in ONNX format:

**Node types:**
- `ComputeNode`: Computational tile with cycle count and compute type
- `LoopNode`: Loop iteration structure (start, end, stride, type: normal/parallel/accumulation/inner)
- `DMANode`: Load/store with tile info (base address, tile size, tile stride, tag lists)
- `DMAWaitNode`: Memory synchronization barrier

**Output:** `tile_graph.onnx` with embedded cycle annotations

### TOGSimulator

**Purpose:** Full system cycle-accurate simulation with shared resources (NoC, DRAM, L2 cache)

**Two execution modes:**

1. **Standalone** (run_standalone, line 512-578):
   ```bash
   /workspace/PyTorchSim/TOGSim/build/bin/Simulator \
       --config CONFIG.yml --models_list TRACE_FILE
   ```
   Used for autotuning and single-kernel timing.

2. **Streaming** (launch_kernel, line 406-420):
   Multiple kernels sent via FIFO pipe to running TOGSim process.
   Used for multi-kernel workloads where inter-kernel effects matter.

**Trace file format:**
```
LAUNCH_KERNEL,kernel_id,device_idx,stream_idx,tog_path,attribute_path,timestamp
DEVICE_SYNC,kernel_id,device_idx,0,"","",0
```

**Attribute file format (YAML):**
```yaml
address_info:
  arg0: 140596224356352
  arg1: 140600978694144
sram_alloc:
  X_buffer: [0, 16384]
  W_buffer: [16384, 32768]
```

---

## Configuration System

### extension_config.py

Loads from environment variables + YAML config file (`TOGSIM_CONFIG`).

**Key settings for new operations:**

| Setting | Source | Effect |
|---------|--------|--------|
| `vpu_num_lanes` | YAML | Number of vector lanes (drives tile splitting) |
| `vpu_vector_length_bits` | YAML | VLEN in bits (256 default) |
| `CONFIG_SPAD_INFO` | YAML | Scratchpad address/size per lane |
| `codegen_mapping_strategy` | YAML | `heuristic`, `autotune`, `external-then-heuristic`, `external-then-autotune` |
| `CONFIG_FUSION` | YAML | Enable operation fusion |
| `CONFIG_FUSION_PROLOGUE` | YAML | Enable prologue fusion |
| `CONFIG_FUSION_REDUCTION_EPILOGUE` | YAML | Enable reduction epilogue fusion |
| `CONFIG_SUBTILE` | YAML | Enable fine-grained subtile DMA |
| `CONFIG_NUM_CORES` | YAML | Number of cores |
| `pytorchsim_functional_mode` | YAML | Enable Spike verification |
| `pytorchsim_timing_mode` | YAML | Enable cycle-accurate simulation |

---

## Kernel Cache Structure

```
{TORCHSIM_DUMP_PATH}/outputs/{hash_prefix}/
  ├── meta.txt                    # Argument metadata
  ├── {key}.mlir                  # Generated MLIR source
  ├── {key}_llvm.mlir             # After mlir-opt passes
  ├── {key}.ll                    # LLVM IR
  ├── {key}.o                     # RISC-V object
  ├── {key}.s                     # RISC-V assembly
  ├── validation_wrapper.c        # C wrapper (functional)
  ├── validation_binary            # Linked binary (Spike)
  ├── cycle_wrapper.c              # C wrapper (timing)
  ├── cycle_binary                 # Linked binary (gem5)
  ├── tile_graph.onnx              # TOG for TOGSim
  ├── m5out/stats.txt              # gem5 cycle counts
  ├── .compile.lock                # File lock
  └── runtime_NNNN/
      ├── arg0/0.raw               # Input tensor data
      ├── output/0.raw             # Output tensor data
      └── attribute/0              # YAML attribute file
```

---

## How To Add a New Operation — Complete Checklist

### Case A: New elementwise/pointwise operation (no custom template needed)

If PyTorch already decomposes your op into supported elementwise ops, it may "just work". If not:

1. **mlir_ops.py**: Add a method to `ExtensionOverrides`:
   ```python
   @staticmethod
   def new_op(operand, *args, **kwargs):
       src_size, dtype = V.kernel.var_info[operand]
       shape = f"vector<{src_size}x{dtype}>"
       return format_mlir_op(f'math.new_op %{operand}', shape), [src_size, dtype]
   ```

2. If the MLIR `math` or `arith` dialect doesn't have this op, you need a **custom MLIR pass** (see Case C).

3. If you need a custom RISC-V instruction (e.g., special hardware unit), see Case D.

### Case B: New compute-heavy operation (needs custom template)

Examples: new pooling type, new attention variant, scatter/gather.

1. **mlir_newop_template.py**: Create template file
   - Subclass `MLIRTemplate`
   - Write Jinja2 template string with MLIR IR (affine loops, DMA ops, compute)
   - Implement `render()` for dimension extraction and tile selection
   - Set fusion flags: `support_epilogue_fusion`, `support_prologue_fusion`, `support_reduction_fusion`

2. **mlir_lowering.py**: Register lowering
   ```python
   from .mlir_newop_template import MLIRNewOpTemplate
   
   def tuned_new_op(input, ...):
       layout = compute_layout(input, ...)
       template = MLIRNewOpTemplate([input], layout, ...)
       return template.generate().output_node()
   
   lowerings.update({
       getattr(aten.new_op, overload): tuned_new_op
       for overload in aten.new_op.overloads()
   })
   ```

3. **mlir_template.py**: If your template needs new DMA patterns or buffer management, extend the base.

4. **Test**: Create `tests/test_new_op.py` following existing test patterns.

### Case C: New MLIR pass (custom lowering logic)

If you need to transform MLIR IR in ways not covered by existing passes:

1. Modify `/workspace/llvm-project/` — add or modify a pass in the MLIR pipeline
2. Add the pass to `mlir_compile_command()` in `extension_codecache.py`
3. Rebuild LLVM/MLIR: `scripts/build_from_source.sh`

### Case D: New RISC-V custom instruction (ISA-level)

If the hardware has a new functional unit or instruction:

1. **LLVM backend** (`/workspace/llvm-project/llvm/lib/Target/RISCV/`):
   - Define instruction in `RISCVInstrInfo*.td`
   - Add instruction selection in `RISCVISelLowering.cpp`

2. **Spike** (`/workspace/riscv-isa-sim/customext/`):
   - Add functional implementation of the instruction
   - Rebuild Spike

3. **gem5** (`/workspace/gem5/` + `gem5_script/vpu_config.py`):
   - Add functional unit model with cycle latency
   - Register in VPU config

4. **MLIR pass**: Update `-test-pytorchsim-to-vcix` to emit the new instruction encoding.

5. **TOGSim** (`TOGSim/src/Core.cc`):
   - Add instruction handling in core execution logic
   - Define cycle cost

### Case E: New decomposition (rewrite existing op into supported ops)

Sometimes the simplest approach is to decompose a complex op into existing supported ops:

1. **mlir_decomposition.py**: Add `@register_decomposition` rule
   ```python
   @register_decomposition(aten.new_complex_op.default)
   def new_complex_op_decomp(input, ...):
       # Rewrite in terms of aten.mm, aten.add, etc.
       return result
   ```

This avoids template/ISA work entirely — the decomposed ops use existing templates.

---

## Key File Quick Reference

| Purpose | File |
|---------|------|
| **Lowering registration** | `PyTorchSimFrontend/mlir/mlir_lowering.py` |
| **Elementwise ops** | `PyTorchSimFrontend/mlir/mlir_ops.py` |
| **Template base class** | `PyTorchSimFrontend/mlir/mlir_template.py` |
| **GEMM template** | `PyTorchSimFrontend/mlir/mlir_gemm_template.py` |
| **BMM template** | `PyTorchSimFrontend/mlir/mlir_bmm_template.py` |
| **Conv templates** | `PyTorchSimFrontend/mlir/mlir_conv_template.py`, `mlir_conv_sb_template.py`, `mlir_conv_sbs_template.py`, `mlir_conv_mt_template.py` |
| **SDPA template** | `PyTorchSimFrontend/mlir/mlir_sdpa_template.py` |
| **Cat template** | `PyTorchSimFrontend/mlir/mlir_cat_template.py` |
| **Sort template** | `PyTorchSimFrontend/mlir/mlir_sort_template.py` |
| **MaxPool template** | `PyTorchSimFrontend/mlir/mlir_maxpool_template.py` |
| **Fusion/scheduling** | `PyTorchSimFrontend/mlir/mlir_scheduling.py` |
| **Codegen backend** | `PyTorchSimFrontend/mlir/mlir_codegen_backend.py` |
| **Common types/utils** | `PyTorchSimFrontend/mlir/mlir_common.py` |
| **Decomposition rules** | `PyTorchSimFrontend/mlir/mlir_decomposition.py` |
| **Compilation pipeline** | `PyTorchSimFrontend/extension_codecache.py` |
| **Configuration** | `PyTorchSimFrontend/extension_config.py` |
| **Op dispatch** | `PyTorchSimFrontend/extension_op.py` |
| **C wrapper codegen** | `PyTorchSimFrontend/mlir/mlir_caller_codegen.py` |
| **Autotuning** | `PyTorchSimFrontend/mlir/mlir_autotune.py` |
| **Simulator wrapper** | `Simulator/simulator.py` |
| **TOG generator** | `AsmParser/tog_generator.py` |
| **gem5 script** | `gem5_script/script_systolic.py` |
| **gem5 VPU config** | `gem5_script/vpu_config.py` |
| **Spike custom ext** | `riscv-isa-sim/customext/` |
| **TOGSim core** | `TOGSim/src/Core.cc` |
| **TOGSim config** | `TOGSim/src/Common.cc` |
| **TOGSim graph parser** | `TOGSim/src/TileGraphParser.cc` |
| **NPU device registration** | `PyTorchSimDevice/torch_openreg/__init__.py` |

---

## MLIR Type System

| PyTorch dtype | MLIR type | Bits |
|---------------|-----------|------|
| `float32` | `f32` | 32 |
| `float64` | `f64` | 64 |
| `float16` | `f16` | 16 |
| `bfloat16` | `bf16` | 16 |
| `int64` | `i64` | 64 |
| `int32` | `i32` | 32 |
| `int16` | `i16` | 16 |
| `int8` | `i8` | 8 |
| `bool` | `i8` | 8 |

---

## Autotuning Flow

When `codegen_mapping_strategy: autotune`:

1. `MLIRTemplateKernel.make_choices()` generates candidate tile sizes
2. Each candidate is compiled through the full pipeline
3. `TOGSimulator.run_standalone(autotune_mode=True)` simulates each
4. Results parsed for `Total_cycle`
5. Best tile size selected and used for final compilation

The autotune loop is in `mlir_autotune.py` and `mlir_template.py`.
