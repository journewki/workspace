# SANA + FALQON PyTorchSim Test

Test code that simplifies the application of FALQON (Block-INT8/FP8 LoRA) training to the SANA Diffusion Transformer, adapted for execution on the PyTorchSim NPU simulator.

## Background

- **SANA**: Diffusion Transformer based on Linear Attention ([paper](https://huggingface.co/papers/2410.10629))
- **FALQON**: Block-INT8/FP8 quantization + LoRA fine-tuning technique (Choi et al., 2025)
- **PyTorchSim**: NPU architecture simulator — generates a TOG via `torch.compile(dynamic=False)` and measures cycles

The original training script (`train_dreambooth_lora_sana_falqon.py`, 2626 lines) has been restructured into per-block isolated tests following the `test_llama.py` / `test_diffusion.py` patterns.

## File Structure

```
tests/Diffusion/
├── test_sana_falqon.py          # FP8 version tests (9 tests)
├── test_sana_falqon_int8.py     # Block-INT8 version tests (11 tests, includes WGRAD rotation)
├── run_test_sana_falqon.sh      # FP8 run script
├── run_test_sana_falqon_int8.sh # Block-INT8 run script
├── README_sana_falqon.md        # This document
└── test_diffusion.py            # Existing UNet tests (for reference)
```

## Execution Environment

### Phase 1: CUDA Validation (Current)

```bash
conda activate diffusers
```

Required packages: `torch>=2.0`, `diffusers>=0.37.0`, CUDA GPU

### Phase 2: PyTorchSim NPU Simulation (Future)

After configuring the PyTorchSim environment, switch to `--device npu`.

## Usage (Block-INT8 Version)

### Run All Tests

```bash
# Using shell script
bash run_test_sana_falqon_int8.sh

# Or run directly
python test_sana_falqon_int8.py --device cuda --tests all
```

### Run Individual Tests

```bash
# FALQON Linear layer standalone (forward + backward)
python test_sana_falqon_int8.py --device cuda --tests falqon_linear

# SANA per-block tests
python test_sana_falqon_int8.py --device cuda --tests linear_attention
python test_sana_falqon_int8.py --device cuda --tests cross_attention
python test_sana_falqon_int8.py --device cuda --tests mixffn

# Transformer block / full model
python test_sana_falqon_int8.py --device cuda --tests transformer_block
python test_sana_falqon_int8.py --device cuda --tests falqon_block
python test_sana_falqon_int8.py --device cuda --tests transformer_forward

# Training tests
python test_sana_falqon_int8.py --device cuda --tests training_step
python test_sana_falqon_int8.py --device cuda --tests flow_matching --num_steps 10

# WGRAD Hadamard rotation tests
python test_sana_falqon_int8.py --device cuda --tests wgrad_rotation
python test_sana_falqon_int8.py --device cuda --tests training_step_rotation --hadamard_size 32
```

### Run Multiple Tests Together

```bash
python test_sana_falqon_int8.py --device cuda --tests "falqon_linear,training_step"
python test_sana_falqon_int8.py --device cuda --tests "wgrad_rotation,training_step_rotation"
```

### PyTorchSim NPU Execution (Phase 2)

```bash
python test_sana_falqon_int8.py --device npu --tests all
```

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--device` | `cuda` | `cuda` (Phase 1), `npu` (Phase 2), `cpu` |
| `--tests` | `all` | Test name(s) to run (comma-separated) |
| `--rank` | `4` | FALQON LoRA rank |
| `--dtype` | `float32` | Data type |
| `--rtol` | `1e-3` | Relative tolerance |
| `--atol` | `1e-3` | Absolute tolerance |
| `--num_steps` | `5` | Number of training steps for the `flow_matching` test |
| `--hadamard_size` | `16` | Hadamard matrix size for WGRAD rotation (must be a power of 2) |

## Test List

Tests are organized bottom-up, from small individual blocks through the full model, training, and rotation validation.

| # | Name | Target | Type |
|---|------|--------|------|
| 1 | `falqon_linear` | FalqonLinearEmulated (forward + backward) | Single layer |
| 2 | `linear_attention` | SanaLinearAttnProcessor2_0 (ReLU linear attention) | Sub-block |
| 3 | `cross_attention` | SanaAttnProcessor2_0 (SDPA cross attention) | Sub-block |
| 4 | `mixffn` | GLUMBConv (3×3 depthwise Conv + GLU) | Sub-block |
| 5 | `transformer_block` | SanaTransformerBlock (attn + cross_attn + FFN) | Block |
| 5b | `falqon_block` | SanaTransformerBlock + FALQON transform | Block |
| 6 | `transformer_forward` | SanaTransformer2DModel (full model forward) | Full model |
| 7 | `training_step` | Forward + Backward + Optimizer + Weight Fusion | Training |
| 8 | `flow_matching` | Flow Matching noise scheduling + multi-step training | Training |
| 9 | `wgrad_rotation` | WGRAD on-the-fly Hadamard rotation math equivalence + CPU vs Device | Rotation |
| 10 | `training_step_rotation` | Full training cycle with WGRAD rotation | Rotation + Training |

## SANA Architecture → Test Mapping

```
SanaTransformer2DModel                    [Test 6: transformer_forward]
├── patch_embed (Conv2d)
├── time_embed (AdaLayerNormSingle)
├── caption_projection + caption_norm
├── transformer_blocks[i]                 [Test 5: transformer_block]
│   ├── norm1 + attn1 (Linear Attention)  [Test 2: linear_attention]
│   │   └── to_q, to_k, to_v, to_out.0   [Test 1: falqon_linear] ← FALQON target
│   ├── norm2 + attn2 (Cross Attention)   [Test 3: cross_attention]
│   │   └── to_q, to_k, to_v, to_out.0   ← FALQON target
│   └── ff (GLUMBConv)                    [Test 4: mixffn]
├── norm_out (SanaModulatedNorm)
└── proj_out (Linear)
```

## FALQON Block-INT8 Emulation

Since INT8 block-wise ops are not registered in PyTorchSim, FALQON's mathematical structure is emulated in BF16/FP32.

```
Original FALQON:  output = INT8_matmul([W_int8 | A_int8], x) → split → W·x
Emulation:        output = matmul([W_bf16 | A_bf16], x)       → split → W·x
```

Preserved core structure:
- **Weight**: `[Q(W) | A]` — combined single matrix (frozen)
- **B**: `[out_features, rank]` — the only trainable parameter
- **Forward**: single matmul → split → main output
- **Backward**: `grad_B = grad_output^T @ (A·x)` (gradient only through B)
- **Weight Fusion**: `W_new = Q(W + B @ A^T)`, B reset to zero

### WGRAD On-the-fly Hadamard Rotation

Following the approach from the NVFP4 paper (NVIDIA, 2025), an on-the-fly Hadamard Transform is applied only in the WGRAD path. No HT is applied in the DGRAD path.

```
Forward:
  result = act @ [W | A]^T  →  split → output [M,N] + XA [M,r]
  XA (BF16) → HT on M dim → save for backward     ← rotation before quantization

Backward WGRAD:
  grad_output (BF16) → HT on M dim
  grad_B = HT(grad).T @ HT(XA)                     ← both sides HT'd
  math: (H·grad).T @ (H·XA) = grad.T · H^T·H · XA = grad.T · XA  ✓

Backward DGRAD:
  grad_input = grad_output @ W_main                 ← unchanged (no HT)
```

Benefits of this approach:
- **No additional memory overhead**: no separate weight copy needed for DGRAD
- **No recomputation after merge**: since there is no DGRAD weight buffer
- **Quantization happens only once**: HT applied in BF16 before quantization (pre-quant)

## Reduced Model Configuration

A smaller model configuration than the actual SANA-1600M is used to improve simulation speed.

| Parameter | Test Config | Actual SANA-1600M |
|-----------|-------------|-------------------|
| inner_dim | 64 | 2240 |
| num_attention_heads | 4 | 70 |
| num_layers | 2 | 20 |
| cross_attention_dim | 64 | 2240 |
| sample_size | 8×8 | 32×32 |
| FALQON rank | 4 | 16 |

## Validation Results (Phase 1, CUDA)

```
[Test 1]  FalqonLinear forward                PASS  (max diff: 6.6e-7)
[Test 1b] FalqonLinear B.grad                 PASS  (max diff: 5.2e-10)
[Test 2]  SanaLinearAttn                      PASS  (max diff: 6.4e-5)
[Test 3]  SanaCrossAttn                       PASS  (max diff: 1.3e-7)
[Test 4]  GLUMBConv (Mix-FFN)                 PASS  (max diff: 3.7e-8)
[Test 5]  SanaTransformerBlock                PASS  (max diff: 2.8e-4)
[Test 5b] SanaTransformerBlock+FALQON         PASS  (max diff: 3.1e-4)
[Test 6]  SanaTransformer2DModel              PASS  (max diff: 2.8e-5)
[Test 7]  FALQON Training Step                PASS  (loss: 2.17 → 2.14)
[Test 8]  Flow Matching Loop (5 steps)        PASS  (loss: 2.57 → 2.42)
[Test 9]  WGRAD Rotation equivalence          PASS  (grad_B diff: 6.98e-10)
[Test 9]  WGRAD Rotation CPU vs Device        PASS  (grad diff: 5.82e-10)
[Test 10] Training Step + WGRAD Rotation      PASS  (loss: 2.11 → 2.07)
```