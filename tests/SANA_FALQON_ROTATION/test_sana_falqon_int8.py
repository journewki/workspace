"""
SANA Diffusion Transformer + FALQON (Block-INT8 LoRA) PyTorchSim Test

Bottom-up block-level tests following test_llama.py / test_diffusion.py patterns.
Each block is independently compiled and compared (CPU vs Device) for cycle measurement.

Phase 1: conda diffusers + CUDA verification (--device cuda)
Phase 2: PyTorchSim NPU simulation          (--device npu)

Block-wise INT8 quantization: exponent-based power-of-2 scaling, 64x64 blocks.
Unlike FP8 (simple float16 round-trip), INT8 uses per-block (64x64)
exponent-based power-of-2 scaling to map float values to int8 range.

Usage:
    python test_sana_falqon_int8.py --device cuda --tests all
    python test_sana_falqon_int8.py --device cuda --tests falqon_linear
    python test_sana_falqon_int8.py --device npu  --tests all
"""

import os
import sys
import re
import copy
import math
import argparse
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Imports from diffusers (SANA model components)
# ---------------------------------------------------------------------------
from diffusers.models.transformers.sana_transformer import (
    SanaTransformer2DModel,
    SanaTransformerBlock,
    GLUMBConv,
    SanaAttnProcessor2_0,
    SanaModulatedNorm,
)
from diffusers.models.attention_processor import Attention, SanaLinearAttnProcessor2_0
from diffusers.models.embeddings import PatchEmbed, PixArtAlphaTextProjection, TimestepEmbedding, Timesteps
from diffusers.models.normalization import AdaLayerNormSingle, RMSNorm


# ---------------------------------------------------------------------------
# Monkey-patch: force .contiguous() after unflatten+permute in transformer block
#
# When unflatten+permute creates a channels_last view inside a compiled graph,
# Inductor may elide the view and pass the raw 3D tensor directly to the conv
# wrapper. The wrapper does .reshape(B,C,H,W) which produces NCHW — a
# *transposed* interpretation vs the intended channels_last layout. Adding
# .contiguous() materialises the view so the conv wrapper receives a proper 4D
# tensor. See experiment_logs/2026-04-17_test5_unflatten_permute_view_elision_bug.md.
# ---------------------------------------------------------------------------
_original_sana_block_forward = SanaTransformerBlock.forward

def _patched_sana_block_forward(self, hidden_states, attention_mask=None,
                                 encoder_hidden_states=None,
                                 encoder_attention_mask=None,
                                 timestep=None, height=None, width=None):
    batch_size = hidden_states.shape[0]

    # 1. Modulation
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        self.scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
    ).chunk(6, dim=1)

    # 2. Self Attention
    norm_hidden_states = self.norm1(hidden_states)
    norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa
    norm_hidden_states = norm_hidden_states.to(hidden_states.dtype)

    attn_output = self.attn1(norm_hidden_states)
    hidden_states = hidden_states + gate_msa * attn_output

    # 3. Cross Attention
    if self.attn2 is not None:
        attn_output = self.attn2(
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        hidden_states = attn_output + hidden_states

    # 4. Feed-forward — .contiguous() added after unflatten+permute
    norm_hidden_states = self.norm2(hidden_states)
    norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp

    norm_hidden_states = norm_hidden_states.unflatten(1, (height, width)).permute(0, 3, 1, 2).contiguous()
    ff_output = self.ff(norm_hidden_states)
    ff_output = ff_output.flatten(2, 3).permute(0, 2, 1)
    hidden_states = hidden_states + gate_mlp * ff_output

    return hidden_states

SanaTransformerBlock.forward = _patched_sana_block_forward


# ===================================================================
# Hadamard Transform utilities (from linear_pytorch.py)
# ===================================================================
def build_hadamard(n: int) -> torch.Tensor:
    """Walsh-Hadamard matrix of order 2^k via Kronecker product of H2."""
    assert n >= 2 and (n & (n - 1)) == 0, f"n must be a power of 2, got {n}"
    H2 = torch.tensor([[1, 1], [1, -1]], dtype=torch.float32)
    H = H2
    while H.shape[0] < n:
        H = torch.kron(H, H2)
    return H / (n ** 0.5)


def groupwise_rotate(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Group-wise rotation: split feature dim into group_size chunks and apply H."""
    *batch_dims, K = x.shape
    N0 = H.shape[0]
    assert K % N0 == 0, f"Feature dim {K} must be divisible by group_size {N0}"
    x_grouped = x.reshape(-1, K // N0, N0)
    x_rotated = torch.einsum('bgn,mn->bgm', x_grouped, H.to(x_grouped.dtype))
    return x_rotated.reshape(*batch_dims, K)


# ===================================================================
# Block-wise INT8 quantization (inlined from int8_ops.py)
# ===================================================================
BLOCK_SIZE = 64
MAX_EXP = 6  # for int8 [-127, 127]


def _ceil_div(a, b):
    return (a + b - 1) // b


def _floor_exp(x_float):
    """Extract floor(log2(abs(x))) as integer, matching Triton's bf16_maxexp/fp32_maxexp."""
    x_abs = x_float.abs()
    # For zero/subnormal values, return -127 (same as Triton)
    result = torch.where(
        x_abs > 0,
        torch.floor(torch.log2(x_abs)).to(torch.int32),
        torch.full_like(x_abs, -127, dtype=torch.int32),
    )
    return result


def _quantize_block_int8(x_block, axis=None):
    """
    Exponent-based INT8 quantization for a single (block_size, block_size) tile.
    Matches Triton's quantize_bf16_to_int8_e8 / quantize_fp32_to_int8_e8.

    Args:
        x_block: [BS, BS] float tensor
        axis: None (sqtile, single scale), 0 (per-col scale), 1 (per-row scale)

    Returns:
        x_int8: [BS, BS] int8
        x_scale: scalar, [1, BS], or [BS, 1] float32 (dequant scale)
    """
    x_float = x_block.float()
    x_floorexp = _floor_exp(x_float)

    if axis is None:
        block_max_exp = x_floorexp.amax()
    elif axis == 0:
        block_max_exp = x_floorexp.amax(dim=0, keepdim=True)  # [1, BS]
    else:  # axis == 1
        block_max_exp = x_floorexp.amax(dim=1, keepdim=True)  # [BS, 1]

    # Clamp safe_exp
    safe_exp = block_max_exp.clamp(min=MAX_EXP - 127, max=MAX_EXP + 63)

    # Power-of-2 scales
    inv_scale = torch.exp2((MAX_EXP - safe_exp).float())
    x_scale = torch.exp2((safe_exp - MAX_EXP).float())

    x_int8 = (x_float * inv_scale).to(torch.int8)

    return x_int8, x_scale


def quantize_int8_pytorch(x, is_sqtile=False, out_trans=False):
    """
    Block-wise INT8 quantization. Drop-in replacement for Triton quantize_int8.

    Args:
        x: [M, N] input tensor (bf16 or fp32)
        is_sqtile: True = single scale per (BS, BS) block; False = separate row/col scales
        out_trans: True = output in transposed layout [N, M]

    Returns:
        x_int8_r, x_scale_r, x_int8_l, x_scale_l
        (same shapes as Triton version)
    """
    assert x.dim() == 2
    M, N = x.shape
    BS = BLOCK_SIZE

    M_blocks = _ceil_div(M, BS)
    N_blocks = _ceil_div(N, BS)

    # Pad to block-aligned
    M_pad = M_blocks * BS
    N_pad = N_blocks * BS
    x_padded = x.float()
    if M_pad != M or N_pad != N:
        x_padded = F.pad(x_padded, (0, N_pad - N, 0, M_pad - M))

    # Reshape into blocks: [M_blocks, BS, N_blocks, BS]
    x_blocks = x_padded.reshape(M_blocks, BS, N_blocks, BS)

    # Determine output shape
    out_shape = (N, M) if out_trans else (M, N)
    scale_r_shape = (_ceil_div(out_shape[0], BS), out_shape[1])
    scale_l_shape = (out_shape[0], _ceil_div(out_shape[1], BS))

    if is_sqtile:
        # Single scale per (BS, BS) block, axis=None
        # Process each block
        int8_out = torch.empty(M_pad, N_pad, dtype=torch.int8, device=x.device)
        scale_r_out = torch.empty(M_blocks, N_pad, dtype=torch.float32, device=x.device)
        scale_l_out = torch.empty(M_pad, N_blocks, dtype=torch.float32, device=x.device)

        for bm in range(M_blocks):
            for bn in range(N_blocks):
                block = x_blocks[bm, :, bn, :]  # [BS, BS]
                q_int8, q_scale = _quantize_block_int8(block, axis=None)
                int8_out[bm * BS:(bm + 1) * BS, bn * BS:(bn + 1) * BS] = q_int8
                # scale_r: [1, BS] broadcast -> store as single value per block row
                scale_r_out[bm, bn * BS:(bn + 1) * BS] = q_scale.squeeze()
                # scale_l: [BS, 1] broadcast -> store as single value per block col
                scale_l_out[bm * BS:(bm + 1) * BS, bn] = q_scale.squeeze()

        # Trim padding
        int8_r = int8_out[:M, :N]
        int8_l = None

        if out_trans:
            int8_r = int8_r.T.contiguous()
            scale_r = scale_l_out[:M, :N_blocks]  # swap and transpose for out_trans
            # For sqtile out_trans: scale_r is [cdiv(N, BS), M], scale_l is [N, cdiv(M, BS)]
            scale_r_t = torch.empty(_ceil_div(N, BS), M, dtype=torch.float32, device=x.device)
            scale_l_t = torch.empty(N, _ceil_div(M, BS), dtype=torch.float32, device=x.device)
            for bm in range(M_blocks):
                for bn in range(N_blocks):
                    s = scale_r_out[bm, bn * BS]  # scalar scale for this block
                    scale_r_t[bn, bm * BS:min((bm + 1) * BS, M)] = s
                    scale_l_t[bn * BS:min((bn + 1) * BS, N), bm] = s
            return int8_r, scale_r_t, int8_l, scale_l_t
        else:
            return int8_r, scale_r_out[:M_blocks, :N], int8_l, scale_l_out[:M, :N_blocks]

    else:
        # Separate row (axis=0) and col (axis=1) quantization
        int8_r_out = torch.empty(M_pad, N_pad, dtype=torch.int8, device=x.device)
        scale_r_out = torch.empty(M_blocks, N_pad, dtype=torch.float32, device=x.device)
        int8_l_out = torch.empty(M_pad, N_pad, dtype=torch.int8, device=x.device)
        scale_l_out = torch.empty(M_pad, N_blocks, dtype=torch.float32, device=x.device)

        for bm in range(M_blocks):
            for bn in range(N_blocks):
                block = x_blocks[bm, :, bn, :]  # [BS, BS]

                # Row-wise quantization (axis=0): scale per column -> [1, BS]
                q_int8_r, q_scale_r = _quantize_block_int8(block, axis=0)
                int8_r_out[bm * BS:(bm + 1) * BS, bn * BS:(bn + 1) * BS] = q_int8_r
                scale_r_out[bm, bn * BS:(bn + 1) * BS] = q_scale_r.squeeze(0)

                # Col-wise quantization (axis=1): scale per row -> [BS, 1]
                q_int8_l, q_scale_l = _quantize_block_int8(block, axis=1)
                int8_l_out[bm * BS:(bm + 1) * BS, bn * BS:(bn + 1) * BS] = q_int8_l
                scale_l_out[bm * BS:(bm + 1) * BS, bn] = q_scale_l.squeeze(1)

        # Trim padding
        int8_r = int8_r_out[:M, :N]
        int8_l = int8_l_out[:M, :N]
        scale_r = scale_r_out[:M_blocks, :N]
        scale_l = scale_l_out[:M, :N_blocks]

        if out_trans:
            # Swap r/l and transpose
            return (
                int8_l.T.contiguous(),   # int8_r output = int8_l transposed
                scale_l.T.contiguous(),  # scale_r output = scale_l transposed
                int8_r.T.contiguous(),   # int8_l output = int8_r transposed
                scale_r.T.contiguous(),  # scale_l output = scale_r transposed
            )
        else:
            return int8_r, scale_r, int8_l, scale_l


def dequantize_int8_pytorch(x_int8, x_scale, block_size=BLOCK_SIZE):
    """
    Block-wise INT8 dequantization. Matches Triton's reconstruct().

    Args:
        x_int8: [M, N] int8
        x_scale: [cdiv(M, BS), N] or [M, cdiv(N, BS)] or [cdiv(M, BS), cdiv(N, BS)]

    Returns:
        x_float: [M, N] float32
    """
    M, N = x_int8.shape
    Ms, Ns = x_scale.shape
    BS = block_size

    if M == Ms:
        # scale_l layout: [M, cdiv(N, BS)]
        x_scale_bc = (
            x_scale.view(M, Ns, 1)
            .expand(M, Ns, BS)
            .reshape(M, Ns * BS)[:, :N]
        )
    elif N == Ns:
        # scale_r layout: [cdiv(M, BS), N]
        x_scale_bc = (
            x_scale.view(Ms, 1, N)
            .expand(Ms, BS, N)
            .reshape(Ms * BS, N)[:M, :]
        )
    else:
        # sqtile layout: [cdiv(M, BS), cdiv(N, BS)]
        x_scale_bc = (
            x_scale.view(Ms, 1, Ns, 1)
            .expand(Ms, BS, Ns, BS)
            .permute(0, 2, 1, 3)
            .reshape(Ms * BS, Ns * BS)[:M, :N]
        )

    return x_int8.float() * x_scale_bc


# ===================================================================
# Small model config for simulation
# ===================================================================
SMALL_SANA_CONFIG = dict(
    in_channels=4,
    out_channels=4,
    num_attention_heads=4,
    attention_head_dim=16,       # inner_dim = 4*16 = 64
    num_layers=2,
    num_cross_attention_heads=2,
    cross_attention_head_dim=32, # cross inner_dim = 2*32 = 64
    cross_attention_dim=64,
    caption_channels=64,
    mlp_ratio=2.5,
    dropout=0.0,
    attention_bias=True,
    sample_size=8,               # 8x8 latent
    patch_size=1,
    norm_elementwise_affine=False,
    norm_eps=1e-6,
    guidance_embeds=False,
    qk_norm=None,
    timestep_scale=1.0,
)

INNER_DIM = SMALL_SANA_CONFIG["num_attention_heads"] * SMALL_SANA_CONFIG["attention_head_dim"]  # 64
FALQON_RANK = 4


# ===================================================================
# Test result comparison (same pattern as test_diffusion.py / test_llama.py)
# ===================================================================
def test_result(name, out, cpu_out, rtol=1e-3, atol=1e-3):
    if torch.allclose(out.cpu().float(), cpu_out.cpu().float(), rtol=rtol, atol=atol):
        msg = f"|{name} Test Passed|"
        print("-" * len(msg))
        print(msg)
        print("-" * len(msg))
    else:
        msg = f"|{name} Test Failed|"
        print("-" * len(msg))
        print(msg)
        print("-" * len(msg))
        diff = torch.max(torch.abs(out.cpu().float() - cpu_out.cpu().float())).item()
        print("device out:", out.detach().cpu())
        print("cpu ref   :", cpu_out.detach().cpu())
        print(f"Max abs diff: {diff}")
        sys.exit(1)


# ===================================================================
# FALQON Emulated Linear Layer (Block-INT8)
# ===================================================================
def _low_rank_decomposition(weight, rank):
    """SVD-based low-rank decomposition: weight ≈ L @ R"""
    U, S, Vh = torch.linalg.svd(weight.float(), full_matrices=False)
    sqrt_S = torch.sqrt(S[:rank])
    L = U[:, :rank] * sqrt_S[None, :]      # [out_features, rank]
    R = sqrt_S[:, None] * Vh[:rank, :]      # [rank, in_features]
    return L, R


def _quantize_emulate_int8(weight):
    """Emulate block-wise INT8 quantization error via quantize-dequantize round-trip.

    Unlike FP8 (simple float16 round-trip), INT8 uses per-block (64x64)
    exponent-based power-of-2 scaling to map float values to int8 range.
    The round-trip introduces block-boundary quantization artifacts.
    """
    int8_data, scale_r, _, _ = quantize_int8_pytorch(weight.float(), is_sqtile=True)
    return dequantize_int8_pytorch(int8_data, scale_r)


class Int8FalqonMatmul(torch.autograd.Function):
    """Custom autograd for FALQON's single-matmul-then-split pattern.

    Forward:  res = input @ [W | A]^T  ->  split -> main_output
    Backward: grad_B = grad_output^T @ A_output   (B is the only trainable param)
              grad_input = grad_output @ W_main^T  (propagate to previous layer)

    WGRAD Hadamard rotation (on-the-fly, BF16 emulation):
      Forward:  XA → HT on M dim → save
      Backward: grad_output → HT on M dim, then grad_B = HT(grad).T @ HT(XA)
      Math: (H·grad).T @ (H·XA) = grad.T · H^T·H · XA = grad.T · XA  ✓
    """

    @staticmethod
    def forward(ctx, input, weight, B, out_features, rank, hadamard_matrix):
        # input: [*, in_features]
        # weight: [out_features + rank, in_features]  (frozen)
        # hadamard_matrix: [d, d] or None
        orig_shape = input.shape
        input_2d = input.reshape(-1, orig_shape[-1])

        # Single matmul: [batch, in] @ [in, out+rank] -> [batch, out+rank]
        res = input_2d @ weight.t()

        main_out = res[:, :out_features]
        A_out = res[:, out_features:]

        # WGRAD HT: apply Hadamard to XA on M dim before saving (pre-quant style)
        if hadamard_matrix is not None and A_out.shape[0] % hadamard_matrix.shape[0] == 0:
            A_out_save = groupwise_rotate(A_out.T, hadamard_matrix).T.contiguous()
        else:
            # A_out is res[:, out_features:] — non-contiguous view with stride
            # [out+rank, 1]. Saved without .contiguous() it triggers a Spike
            # DMA over-read (memref declared size_of(slice), actual access uses
            # parent stride). See experiment_logs/2026-04-09_conv_backward_and_sana_falqon_fixes.md.
            A_out_save = A_out.contiguous()

        ctx.save_for_backward(weight[:out_features, :].contiguous(), A_out_save)
        ctx.orig_shape = orig_shape
        ctx.hadamard_matrix = hadamard_matrix

        return main_out.reshape(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, grad_output):
        W_main, A_out_saved = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = ctx.hadamard_matrix

        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])

        # DGRAD: grad_input = grad_output @ W_main  (no HT, unchanged)
        grad_input = grad_output_2d @ W_main
        grad_input = grad_input.reshape(orig_shape)

        # WGRAD: grad_B = grad_output^T @ A_out  -> shape [out_features, rank]
        if H is not None and grad_output_2d.shape[0] % H.shape[0] == 0:
            # On-the-fly HT on grad_output (M dim), A_out already HT'd from forward
            grad_rot = groupwise_rotate(grad_output_2d.T, H).T.contiguous()
            grad_B = grad_rot.t() @ A_out_saved
        else:
            grad_B = grad_output_2d.t() @ A_out_saved

        return grad_input, None, grad_B, None, None, None


class Int8FalqonLinearEmulated(nn.Module):
    """FALQON Block-INT8 Linear emulation in BF16/FP32.

    Preserves FALQON's core structure:
    - weight = [Q(W) | A] concatenated, frozen
    - B = [out_features, rank], only trainable parameter
    - Forward: single matmul -> split -> main output
    - Backward: grad flows only to B
    - Weight fusion: merge B @ A^T into W, reset B to zero

    Optional WGRAD Hadamard rotation (on-the-fly, BF16 emulation):
    - Forward: XA → HT on M dim → save
    - Backward WGRAD: grad → HT on M dim, grad_B = HT(grad).T @ HT(XA)
    - Backward DGRAD: unchanged (no HT)

    Original FALQON uses INT8 block-wise quantization; this version uses the same
    dtype as the model with block-wise INT8-based quantization emulation for SVD
    initialization. Quantization uses per-block (64x64) exponent-based power-of-2
    scaling to map float values to int8 range.
    """

    def __init__(self, in_features, out_features, rank, bias=True,
                 hadamard_wgrad=False, hadamard_size=0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.hadamard_wgrad = hadamard_wgrad

        # [out_features + rank, in_features] — frozen
        self.weight = nn.Parameter(
            torch.zeros(out_features + rank, in_features), requires_grad=False
        )
        # [out_features, rank] — trainable
        self.B = nn.Parameter(torch.zeros(out_features, rank))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # Hadamard matrix for WGRAD rotation
        if hadamard_wgrad and hadamard_size > 0:
            H = build_hadamard(hadamard_size)
            self.register_buffer('hadamard_matrix', H)
        else:
            self.register_buffer('hadamard_matrix', None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, rank: int,
                    hadamard_wgrad: bool = False, hadamard_size: int = 0):
        """Convert nn.Linear to FALQON structure with SVD initialization.

        Uses block-wise INT8 quantization (64x64 blocks, exponent-based power-of-2
        scaling) to compute the quantization error for SVD decomposition.
        """
        in_f = linear.in_features
        out_f = linear.out_features
        has_bias = linear.bias is not None

        module = cls(in_f, out_f, rank, bias=has_bias,
                     hadamard_wgrad=hadamard_wgrad, hadamard_size=hadamard_size)

        W = linear.weight.data.float()  # [out_features, in_features]

        # Emulate Block-INT8 quantization
        Q_W = _quantize_emulate_int8(W)
        E = W - Q_W  # quantization error

        # SVD decomposition of error: E ≈ L @ R
        L, R = _low_rank_decomposition(E, rank)  # L:[out,rank], R:[rank,in]

        A = R   # frozen, embedded in weight
        B = torch.zeros(out_f, rank, dtype=W.dtype)

        # Concatenate: weight = [Q(W); A]  shape [out+rank, in]
        merged = torch.cat([Q_W, A], dim=0)
        module.weight.data.copy_(merged)
        module.B.data.copy_(B)

        if has_bias:
            module.bias.data.copy_(linear.bias.data)

        return module

    def forward(self, x):
        out = Int8FalqonMatmul.apply(
            x, self.weight, self.B, self.out_features, self.rank,
            self.hadamard_matrix,
        )
        if self.bias is not None:
            out = out + self.bias
        return out

    @torch.no_grad()
    def apply_delta_weight(self):
        """FALQON weight fusion: merge B @ A^T into main weight, reset B."""
        W_main = self.weight.data[:self.out_features, :]   # [out, in]
        A = self.weight.data[self.out_features:, :]         # [rank, in]

        # delta = B @ A  -> [out, in]
        delta = self.B.data @ A

        # Update main weight
        W_new = W_main + delta

        # Re-emulate Block-INT8 quantization (simulates INT8 re-quantization)
        W_new_q = _quantize_emulate_int8(W_new)

        # Store residual for next merge (quantization error accumulation)
        # (simplified: we don't carry residual in this emulation)

        self.weight.data[:self.out_features, :] = W_new_q
        self.B.data.zero_()

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bias={self.bias is not None}"
        )


# ===================================================================
# SANA model FALQON conversion (Block-INT8)
# ===================================================================
def convert_to_falqon_int8(model, target_modules, rank,
                           hadamard_wgrad=False, hadamard_size=0):
    """Replace target nn.Linear modules with Int8FalqonLinearEmulated.

    Args:
        model: SanaTransformer2DModel or sub-block
        target_modules: list of module name suffixes, e.g. ["to_q", "to_k", "to_v", "to_out.0"]
        rank: FALQON low-rank dimension
        hadamard_wgrad: enable WGRAD on-the-fly Hadamard rotation
        hadamard_size: Hadamard matrix size (must be power of 2, 0=disabled)
    """
    pattern = re.compile(r".*(" + "|".join(re.escape(m) for m in target_modules) + r")$")
    replacements = []

    for full_name, module in model.named_modules():
        if pattern.match(full_name) and isinstance(module, nn.Linear):
            replacements.append(full_name)

    for full_name in replacements:
        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            if p.isdigit():
                parent = parent[int(p)]
            else:
                parent = getattr(parent, p)
        attr = parts[-1]
        old_linear = getattr(parent, attr)
        new_module = Int8FalqonLinearEmulated.from_linear(
            old_linear, rank,
            hadamard_wgrad=hadamard_wgrad, hadamard_size=hadamard_size,
        )
        setattr(parent, attr, new_module)

    return model, replacements


def apply_delta_weight_all_int8(model):
    """Apply weight fusion on all Int8FalqonLinearEmulated modules."""
    for module in model.modules():
        if isinstance(module, Int8FalqonLinearEmulated):
            module.apply_delta_weight()


# ===================================================================
# Test 1: FALQON Linear — single layer forward + backward
# ===================================================================
@torch.no_grad()
def run_falqon_linear_forward_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 1] Int8FalqonLinearEmulated Forward")
    print("=" * 60)

    in_f, out_f, rank = 64, 64, FALQON_RANK
    base_linear = nn.Linear(in_f, out_f, bias=True)

    cpu_mod = Int8FalqonLinearEmulated.from_linear(base_linear, rank).eval()
    dev_mod = copy.deepcopy(cpu_mod).to(device).eval()
    dev_mod_compiled = torch.compile(dev_mod, dynamic=False)

    g = torch.Generator().manual_seed(0)
    x_cpu = torch.randn(2, 8, in_f, generator=g)
    x_dev = x_cpu.to(device)

    out_cpu = cpu_mod(x_cpu)
    out_dev = dev_mod_compiled(x_dev)

    test_result("FalqonLinear forward", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())
    print("FalqonLinear forward test done.")


def run_falqon_linear_backward_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 1b] Int8FalqonLinearEmulated Backward (B.grad)")
    print("=" * 60)

    in_f, out_f, rank = 64, 64, FALQON_RANK
    base_linear = nn.Linear(in_f, out_f, bias=True)

    cpu_mod = Int8FalqonLinearEmulated.from_linear(base_linear, rank)
    cpu_mod.weight.requires_grad_(False)
    cpu_mod.B.requires_grad_(True)

    dev_mod = copy.deepcopy(cpu_mod).to(device)
    dev_mod.weight.requires_grad_(False)
    dev_mod.B.requires_grad_(True)

    g = torch.Generator().manual_seed(0)
    x_cpu = torch.randn(2, 8, in_f, generator=g)
    target_cpu = torch.randn(2, 8, out_f, generator=g)
    x_dev = x_cpu.to(device)
    target_dev = target_cpu.to(device)

    # CPU forward + backward
    out_cpu = cpu_mod(x_cpu)
    loss_cpu = F.mse_loss(out_cpu, target_cpu)
    loss_cpu.backward()

    # Device forward + backward
    out_dev = dev_mod(x_dev)
    loss_dev = F.mse_loss(out_dev, target_dev)
    loss_dev.backward()

    test_result("FalqonLinear B.grad", dev_mod.B.grad, cpu_mod.B.grad, rtol=rtol, atol=atol)
    print("Max grad diff >", torch.max(torch.abs(dev_mod.B.grad.cpu().float() - cpu_mod.B.grad.float())).item())
    assert cpu_mod.weight.grad is None, "weight should not have gradient"
    print("Confirmed: weight.grad is None (frozen)")
    print("FalqonLinear backward test done.")


# ===================================================================
# Test 2: SANA Linear Attention block
# ===================================================================
@torch.no_grad()
def run_sana_linear_attention_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 2] SANA Linear Attention (SanaLinearAttnProcessor2_0)")
    print("=" * 60)

    dim = INNER_DIM
    heads = SMALL_SANA_CONFIG["num_attention_heads"]
    head_dim = SMALL_SANA_CONFIG["attention_head_dim"]

    base_attn = Attention(
        query_dim=dim,
        heads=heads,
        dim_head=head_dim,
        dropout=0.0,
        bias=True,
        cross_attention_dim=None,  # self-attention
        processor=SanaLinearAttnProcessor2_0(),
    ).eval()

    cpu_attn = copy.deepcopy(base_attn).eval()
    dev_attn = base_attn.to(device).eval()
    dev_attn_compiled = torch.compile(dev_attn, dynamic=False)

    batch, seq = 1, 64  # 8x8 patches
    g = torch.Generator().manual_seed(0)
    x_cpu = torch.randn(batch, seq, dim, generator=g)
    x_dev = x_cpu.to(device)

    out_cpu = cpu_attn(x_cpu)
    out_dev = dev_attn_compiled(x_dev)

    test_result("SanaLinearAttn forward", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())
    print("SANA Linear Attention test done.")


# ===================================================================
# Test 3: SANA Cross Attention block
# ===================================================================
@torch.no_grad()
def run_sana_cross_attention_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 3] SANA Cross Attention (SanaAttnProcessor2_0)")
    print("=" * 60)

    dim = INNER_DIM
    cross_heads = SMALL_SANA_CONFIG["num_cross_attention_heads"]
    cross_head_dim = SMALL_SANA_CONFIG["cross_attention_head_dim"]
    cross_dim = SMALL_SANA_CONFIG["cross_attention_dim"]

    base_attn = Attention(
        query_dim=dim,
        heads=cross_heads,
        dim_head=cross_head_dim,
        dropout=0.0,
        bias=True,
        cross_attention_dim=cross_dim,
        out_bias=True,
        processor=SanaAttnProcessor2_0(),
    ).eval()

    cpu_attn = copy.deepcopy(base_attn).eval()
    dev_attn = base_attn.to(device).eval()
    dev_attn_compiled = torch.compile(dev_attn, dynamic=False)

    batch, seq, enc_seq = 1, 64, 16
    g = torch.Generator().manual_seed(0)
    x_cpu = torch.randn(batch, seq, dim, generator=g)
    enc_cpu = torch.randn(batch, enc_seq, cross_dim, generator=g)
    x_dev = x_cpu.to(device)
    enc_dev = enc_cpu.to(device)

    out_cpu = cpu_attn(x_cpu, encoder_hidden_states=enc_cpu)
    out_dev = dev_attn_compiled(x_dev, encoder_hidden_states=enc_dev)

    test_result("SanaCrossAttn forward", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())
    print("SANA Cross Attention test done.")


# ===================================================================
# Test 4: SANA Mix-FFN (GLUMBConv)
# ===================================================================
@torch.no_grad()
def run_sana_mixffn_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 4] SANA Mix-FFN (GLUMBConv)")
    print("=" * 60)

    dim = INNER_DIM
    ratio = SMALL_SANA_CONFIG["mlp_ratio"]

    base_ff = GLUMBConv(dim, dim, ratio, norm_type=None, residual_connection=False).eval()

    cpu_ff = copy.deepcopy(base_ff).eval()
    dev_ff = base_ff.to(device).eval()
    dev_ff_compiled = torch.compile(dev_ff, dynamic=False)

    batch, h, w = 1, 8, 8
    g = torch.Generator().manual_seed(0)
    # GLUMBConv expects [B, C, H, W]
    x_cpu = torch.randn(batch, dim, h, w, generator=g)
    x_dev = x_cpu.to(device)

    out_cpu = cpu_ff(x_cpu)
    out_dev = dev_ff_compiled(x_dev)

    test_result("GLUMBConv (Mix-FFN) forward", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())
    print("SANA Mix-FFN test done.")


# ===================================================================
# Test 5: SANA Transformer Block (single block)
# ===================================================================
@torch.no_grad()
def run_sana_transformer_block_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 5] SanaTransformerBlock (single block)")
    print("=" * 60)

    dim = INNER_DIM
    cfg = SMALL_SANA_CONFIG

    base_block = SanaTransformerBlock(
        dim=dim,
        num_attention_heads=cfg["num_attention_heads"],
        attention_head_dim=cfg["attention_head_dim"],
        dropout=cfg["dropout"],
        num_cross_attention_heads=cfg["num_cross_attention_heads"],
        cross_attention_head_dim=cfg["cross_attention_head_dim"],
        cross_attention_dim=cfg["cross_attention_dim"],
        attention_bias=cfg["attention_bias"],
        norm_elementwise_affine=cfg["norm_elementwise_affine"],
        norm_eps=cfg["norm_eps"],
        mlp_ratio=cfg["mlp_ratio"],
        qk_norm=cfg["qk_norm"],
    ).eval()

    cpu_block = copy.deepcopy(base_block).eval()
    dev_block = base_block.to(device).eval()
    dev_block_compiled = torch.compile(dev_block, dynamic=False)

    batch, seq, h, w = 1, 64, 8, 8
    enc_seq = 16
    g = torch.Generator().manual_seed(0)

    hidden_cpu = torch.randn(batch, seq, dim, generator=g)
    enc_cpu = torch.randn(batch, enc_seq, cfg["cross_attention_dim"], generator=g)
    # timestep modulation: [B, 6*dim] from AdaLayerNormSingle
    timestep_cpu = torch.randn(batch, 6, dim, generator=g)

    hidden_dev = hidden_cpu.to(device)
    enc_dev = enc_cpu.to(device)
    timestep_dev = timestep_cpu.to(device)

    out_cpu = cpu_block(
        hidden_states=hidden_cpu,
        encoder_hidden_states=enc_cpu,
        timestep=timestep_cpu,
        height=h,
        width=w,
    )
    out_dev = dev_block_compiled(
        hidden_states=hidden_dev,
        encoder_hidden_states=enc_dev,
        timestep=timestep_dev,
        height=h,
        width=w,
    )

    test_result("SanaTransformerBlock forward", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())
    print("SanaTransformerBlock test done.")


# ===================================================================
# Test 6: Full SanaTransformer2DModel forward
# ===================================================================
@torch.no_grad()
def run_sana_transformer_forward_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 6] SanaTransformer2DModel forward (full model)")
    print("=" * 60)

    cfg = SMALL_SANA_CONFIG
    base_model = SanaTransformer2DModel(**cfg).eval()

    cpu_model = copy.deepcopy(base_model).eval()
    dev_model = base_model.to(device).eval()
    dev_model_compiled = torch.compile(dev_model, dynamic=False)

    batch = 1
    h = w = cfg["sample_size"]  # 8
    in_ch = cfg["in_channels"]  # 4
    enc_seq = 16
    g = torch.Generator().manual_seed(0)

    latent_cpu = torch.randn(batch, in_ch, h, w, generator=g)
    enc_cpu = torch.randn(batch, enc_seq, cfg["caption_channels"], generator=g)
    timestep_cpu = torch.tensor([500.0])

    latent_dev = latent_cpu.to(device)
    enc_dev = enc_cpu.to(device)
    timestep_dev = timestep_cpu.to(device)

    out_cpu = cpu_model(
        hidden_states=latent_cpu,
        encoder_hidden_states=enc_cpu,
        timestep=timestep_cpu,
        return_dict=False,
    )[0]

    out_dev = dev_model_compiled(
        hidden_states=latent_dev,
        encoder_hidden_states=enc_dev,
        timestep=timestep_dev,
        return_dict=False,
    )[0]

    test_result("SanaTransformer2DModel forward", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())
    print("SanaTransformer2DModel forward test done.")


# ===================================================================
# Test 7: FALQON Training Step (forward + backward + optimizer + weight fusion)
# ===================================================================
def run_falqon_training_step_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 7] FALQON Training Step (full training cycle)")
    print("=" * 60)

    cfg = SMALL_SANA_CONFIG
    rank = FALQON_RANK
    target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    # Build model
    model = SanaTransformer2DModel(**cfg)
    model.requires_grad_(False)

    # Convert to FALQON Block-INT8
    model, converted = convert_to_falqon_int8(model, target_modules, rank)
    print(f"Converted {len(converted)} layers to Int8FalqonLinearEmulated")
    for name in converted[:4]:
        print(f"  - {name}")
    if len(converted) > 4:
        print(f"  ... and {len(converted) - 4} more")

    # Move to device BEFORE capturing `trainable`; .to(device) creates new
    # Parameter objects for a different device, and the stale CPU Parameters
    # would never receive gradients.
    model = model.to(device)

    # Only B parameters are trainable
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable)} (all B matrices)")
    total_params = sum(p.numel() for p in trainable)
    print(f"Total trainable params: {total_params}")

    optimizer = torch.optim.AdamW(trainable, lr=1e-3)

    # Synthetic data (generate on CPU, move to device)
    batch = 1
    h = w = cfg["sample_size"]
    in_ch = cfg["in_channels"]
    enc_seq = 16
    g = torch.Generator().manual_seed(42)

    latent = torch.randn(batch, in_ch, h, w, generator=g).to(device)
    enc = torch.randn(batch, enc_seq, cfg["caption_channels"], generator=g).to(device)
    timestep = torch.tensor([500.0], device=device)
    noise = torch.randn(batch, in_ch, h, w, generator=g).to(device)

    # Flow matching target
    sigma = torch.tensor([0.5], device=device).reshape(1, 1, 1, 1)
    noisy_input = (1.0 - sigma) * latent + sigma * noise
    target = noise - latent  # velocity target

    # Compile the model for NPU (eager convolution not supported on NPU device)
    compiled_model = torch.compile(model, dynamic=False)

    # --- Training Step ---
    print("\n--- Step 1 ---")
    optimizer.zero_grad()

    pred = compiled_model(
        hidden_states=noisy_input,
        encoder_hidden_states=enc,
        timestep=timestep,
        return_dict=False,
    )[0]

    loss = F.mse_loss(pred, target)
    print(f"Loss: {loss.item():.6f}")
    loss.backward()

    # Check B gradients exist
    has_grad = all(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)
    print(f"All B matrices have non-zero gradients: {has_grad}")
    assert has_grad, "B matrices should have gradients after backward"

    optimizer.step()

    # Weight fusion (outside compile graph)
    apply_delta_weight_all_int8(model)

    # Verify B is zeroed after fusion
    all_zero = all(
        m.B.data.abs().sum() == 0
        for m in model.modules()
        if isinstance(m, Int8FalqonLinearEmulated)
    )
    print(f"All B matrices zeroed after fusion: {all_zero}")
    assert all_zero, "B should be zero after apply_delta_weight"

    # --- Step 2: verify model still works after fusion ---
    print("\n--- Step 2 ---")
    optimizer.zero_grad()

    pred2 = compiled_model(
        hidden_states=noisy_input,
        encoder_hidden_states=enc,
        timestep=timestep,
        return_dict=False,
    )[0]

    loss2 = F.mse_loss(pred2, target)
    print(f"Loss: {loss2.item():.6f}")
    loss2.backward()
    optimizer.step()
    apply_delta_weight_all_int8(model)

    print(f"\nLoss change: {loss.item():.6f} -> {loss2.item():.6f}")
    print("FALQON Training Step test done.")


# ===================================================================
# Test 8: Flow Matching Training Loop (multiple steps)
# ===================================================================
def run_falqon_flow_matching_test(device, num_steps=5, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print(f"[Test 8] FALQON Flow Matching Training Loop ({num_steps} steps)")
    print("=" * 60)

    cfg = SMALL_SANA_CONFIG
    rank = FALQON_RANK
    target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    # Build and convert model
    model = SanaTransformer2DModel(**cfg)
    model.requires_grad_(False)
    model, converted = convert_to_falqon_int8(model, target_modules, rank)
    model = model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)

    # Compile the model for NPU (eager convolution not supported on NPU device)
    compiled_model = torch.compile(model, dynamic=False)

    batch = 1
    h = w = cfg["sample_size"]
    in_ch = cfg["in_channels"]
    enc_seq = 16

    losses = []
    for step in range(num_steps):
        g = torch.Generator().manual_seed(step)
        latent = torch.randn(batch, in_ch, h, w, generator=g).to(device)
        noise = torch.randn(batch, in_ch, h, w, generator=g).to(device)
        enc = torch.randn(batch, enc_seq, cfg["caption_channels"], generator=g).to(device)

        # Flow matching: sample random sigma
        u = torch.rand(batch, generator=torch.Generator().manual_seed(step + 100))
        sigma = u.reshape(batch, 1, 1, 1).to(device)

        noisy_input = (1.0 - sigma) * latent + sigma * noise
        target = noise - latent
        timestep = (u * 1000).to(device)

        # Training step
        optimizer.zero_grad()
        pred = compiled_model(
            hidden_states=noisy_input,
            encoder_hidden_states=enc,
            timestep=timestep,
            return_dict=False,
        )[0]
        loss = F.mse_loss(pred, target)
        loss.backward()
        optimizer.step()

        # FALQON weight fusion
        apply_delta_weight_all_int8(model)

        losses.append(loss.item())
        print(f"  Step {step+1}/{num_steps}: loss = {loss.item():.6f}")

    print(f"\nLoss trajectory: {' -> '.join(f'{l:.4f}' for l in losses)}")
    print(f"Loss change: {losses[0]:.6f} -> {losses[-1]:.6f} (delta={losses[-1]-losses[0]:.6f})")
    print("FALQON Flow Matching test done.")


# ===================================================================
# Test 5b: SANA Transformer Block with FALQON conversion
# ===================================================================
@torch.no_grad()
def run_sana_falqon_block_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 5b] SanaTransformerBlock + FALQON Block-INT8 conversion")
    print("=" * 60)

    dim = INNER_DIM
    cfg = SMALL_SANA_CONFIG
    rank = FALQON_RANK
    target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    base_block = SanaTransformerBlock(
        dim=dim,
        num_attention_heads=cfg["num_attention_heads"],
        attention_head_dim=cfg["attention_head_dim"],
        dropout=cfg["dropout"],
        num_cross_attention_heads=cfg["num_cross_attention_heads"],
        cross_attention_head_dim=cfg["cross_attention_head_dim"],
        cross_attention_dim=cfg["cross_attention_dim"],
        attention_bias=cfg["attention_bias"],
        norm_elementwise_affine=cfg["norm_elementwise_affine"],
        norm_eps=cfg["norm_eps"],
        mlp_ratio=cfg["mlp_ratio"],
        qk_norm=cfg["qk_norm"],
    ).eval()

    # Convert to FALQON Block-INT8
    base_block.requires_grad_(False)
    base_block, converted = convert_to_falqon_int8(base_block, target_modules, rank)
    print(f"Converted {len(converted)} layers in block")

    cpu_block = copy.deepcopy(base_block).eval()
    dev_block = base_block.to(device).eval()
    dev_block_compiled = torch.compile(dev_block, dynamic=False)

    batch, seq, h, w = 1, 64, 8, 8
    enc_seq = 16
    g = torch.Generator().manual_seed(0)

    hidden_cpu = torch.randn(batch, seq, dim, generator=g)
    enc_cpu = torch.randn(batch, enc_seq, cfg["cross_attention_dim"], generator=g)
    timestep_cpu = torch.randn(batch, 6, dim, generator=g)

    hidden_dev = hidden_cpu.to(device)
    enc_dev = enc_cpu.to(device)
    timestep_dev = timestep_cpu.to(device)

    out_cpu = cpu_block(
        hidden_states=hidden_cpu,
        encoder_hidden_states=enc_cpu,
        timestep=timestep_cpu,
        height=h,
        width=w,
    )
    out_dev = dev_block_compiled(
        hidden_states=hidden_dev,
        encoder_hidden_states=enc_dev,
        timestep=timestep_dev,
        height=h,
        width=w,
    )

    test_result("SanaTransformerBlock+FALQON Block-INT8 forward", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())
    print("SanaTransformerBlock+FALQON Block-INT8 test done.")


# ===================================================================
# Test 9: WGRAD Rotation — mathematical equivalence + CPU vs Device
# ===================================================================
def run_falqon_wgrad_rotation_test(device, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print("[Test 9] FALQON WGRAD On-the-fly Hadamard Rotation")
    print("=" * 60)

    in_f, out_f, rank = 64, 64, FALQON_RANK
    hadamard_size = 32  # must divide M dim (batch*seq), matches BLOCK_SIZE=32

    base_linear = nn.Linear(in_f, out_f, bias=True)

    # Module WITHOUT rotation
    mod_no_rot = Int8FalqonLinearEmulated.from_linear(base_linear, rank)
    mod_no_rot.weight.requires_grad_(False)
    mod_no_rot.B.requires_grad_(True)

    # Module WITH rotation (same weights)
    mod_rot = Int8FalqonLinearEmulated.from_linear(
        base_linear, rank, hadamard_wgrad=True, hadamard_size=hadamard_size,
    )
    mod_rot.weight.requires_grad_(False)
    mod_rot.B.requires_grad_(True)

    # Verify same weights
    assert torch.equal(mod_no_rot.weight.data, mod_rot.weight.data), "Weights should be identical"

    # Input: M dim must be divisible by hadamard_size
    # batch=2, seq=16 → M = 2*16 = 32 = hadamard_size ✓
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 16, in_f, generator=g)
    target = torch.randn(2, 16, out_f, generator=g)

    # --- Part 1: Mathematical equivalence (BF16 emulation: HT is no-op) ---
    print("\n--- Part 1: Mathematical equivalence (CPU) ---")
    out_no_rot = mod_no_rot(x)
    loss_no_rot = F.mse_loss(out_no_rot, target)
    loss_no_rot.backward()

    out_rot = mod_rot(x)
    loss_rot = F.mse_loss(out_rot, target)
    loss_rot.backward()

    # Forward outputs should be identical (rotation only affects backward WGRAD)
    fwd_diff = torch.max(torch.abs(out_no_rot - out_rot)).item()
    print(f"Forward output max diff: {fwd_diff}")
    assert fwd_diff == 0.0, "Forward should be identical (rotation is backward-only)"

    # grad_B: in exact BF16 arithmetic, (H·g).T @ (H·x) == g.T @ x
    grad_diff = torch.max(torch.abs(mod_no_rot.B.grad - mod_rot.B.grad)).item()
    print(f"grad_B max diff (no_rot vs rot): {grad_diff:.2e}")
    assert grad_diff < 1e-4, f"grad_B should be nearly identical due to orthogonality, got diff={grad_diff}"
    print("Mathematical equivalence: PASSED")

    # --- Part 2: CPU vs Device (NPU correctness) ---
    print("\n--- Part 2: CPU vs Device comparison ---")
    cpu_mod = Int8FalqonLinearEmulated.from_linear(
        base_linear, rank, hadamard_wgrad=True, hadamard_size=hadamard_size,
    )
    cpu_mod.weight.requires_grad_(False)
    cpu_mod.B.requires_grad_(True)

    dev_mod = copy.deepcopy(cpu_mod).to(device)
    dev_mod.weight.requires_grad_(False)
    dev_mod.B.requires_grad_(True)

    g2 = torch.Generator().manual_seed(42)
    x_cpu = torch.randn(2, 16, in_f, generator=g2)
    target_cpu = torch.randn(2, 16, out_f, generator=g2)
    x_dev = x_cpu.to(device)
    target_dev = target_cpu.to(device)

    # CPU forward + backward
    out_cpu = cpu_mod(x_cpu)
    loss_cpu = F.mse_loss(out_cpu, target_cpu)
    loss_cpu.backward()

    # Device forward + backward
    out_dev = dev_mod(x_dev)
    loss_dev = F.mse_loss(out_dev, target_dev)
    loss_dev.backward()

    test_result("WGRAD Rotation forward (CPU vs Device)", out_dev, out_cpu, rtol=rtol, atol=atol)
    print("Max forward diff >", torch.max(torch.abs(out_dev.cpu().float() - out_cpu.float())).item())

    test_result("WGRAD Rotation B.grad (CPU vs Device)", dev_mod.B.grad, cpu_mod.B.grad, rtol=rtol, atol=atol)
    print("Max grad diff >", torch.max(torch.abs(dev_mod.B.grad.cpu().float() - cpu_mod.B.grad.float())).item())

    print("FALQON WGRAD Rotation test done.")


# ===================================================================
# Test 10: FALQON Training Step with WGRAD Rotation
# ===================================================================
def run_falqon_training_step_rotation_test(device, hadamard_size=32, rtol=1e-3, atol=1e-3):
    print("\n" + "=" * 60)
    print(f"[Test 10] FALQON Training Step + WGRAD Rotation (H={hadamard_size})")
    print("=" * 60)

    cfg = SMALL_SANA_CONFIG
    rank = FALQON_RANK
    target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    # Build model with WGRAD rotation
    model = SanaTransformer2DModel(**cfg)
    model.requires_grad_(False)
    model, converted = convert_to_falqon_int8(
        model, target_modules, rank,
        hadamard_wgrad=True, hadamard_size=hadamard_size,
    )
    print(f"Converted {len(converted)} layers with WGRAD Hadamard (size={hadamard_size})")

    # Verify Hadamard matrices are set
    h_count = sum(
        1 for m in model.modules()
        if isinstance(m, Int8FalqonLinearEmulated) and m.hadamard_matrix is not None
    )
    print(f"Modules with Hadamard matrix: {h_count}")
    assert h_count == len(converted), "All converted modules should have Hadamard matrix"

    # Move to device BEFORE capturing `trainable` to avoid stale CPU Parameters.
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-3)

    # Compile the model for NPU (eager convolution not supported on NPU device)
    compiled_model = torch.compile(model, dynamic=False)

    batch = 1
    h = w = cfg["sample_size"]
    in_ch = cfg["in_channels"]
    enc_seq = 16
    g = torch.Generator().manual_seed(42)

    latent = torch.randn(batch, in_ch, h, w, generator=g).to(device)
    enc = torch.randn(batch, enc_seq, cfg["caption_channels"], generator=g).to(device)
    timestep = torch.tensor([500.0], device=device)
    noise = torch.randn(batch, in_ch, h, w, generator=g).to(device)

    sigma = torch.tensor([0.5], device=device).reshape(1, 1, 1, 1)
    noisy_input = (1.0 - sigma) * latent + sigma * noise
    target = noise - latent

    # --- Step 1 ---
    print("\n--- Step 1 ---")
    optimizer.zero_grad()
    pred = compiled_model(
        hidden_states=noisy_input,
        encoder_hidden_states=enc,
        timestep=timestep,
        return_dict=False,
    )[0]
    loss = F.mse_loss(pred, target)
    print(f"Loss: {loss.item():.6f}")
    loss.backward()

    has_grad = all(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)
    print(f"All B matrices have non-zero gradients: {has_grad}")
    assert has_grad, "B matrices should have gradients after backward"

    optimizer.step()
    apply_delta_weight_all_int8(model)

    all_zero = all(
        m.B.data.abs().sum() == 0
        for m in model.modules()
        if isinstance(m, Int8FalqonLinearEmulated)
    )
    print(f"All B matrices zeroed after fusion: {all_zero}")
    assert all_zero, "B should be zero after apply_delta_weight"

    # --- Step 2 ---
    print("\n--- Step 2 ---")
    optimizer.zero_grad()
    pred2 = compiled_model(
        hidden_states=noisy_input,
        encoder_hidden_states=enc,
        timestep=timestep,
        return_dict=False,
    )[0]
    loss2 = F.mse_loss(pred2, target)
    print(f"Loss: {loss2.item():.6f}")
    loss2.backward()
    optimizer.step()
    apply_delta_weight_all_int8(model)

    print(f"\nLoss change: {loss.item():.6f} -> {loss2.item():.6f}")
    print("FALQON Training Step + WGRAD Rotation test done.")


# ===================================================================
# Device setup
# ===================================================================
def get_device(device_str):
    if device_str == "npu":
        sys.path.append(os.environ.get("PYTORCHSIM_ROOT_PATH", "/workspace/PyTorchSim"))
        import torch_openreg  # noqa: F401
        torch.compiler.is_compiling = lambda: True  # FIXME: same workaround as test_llama.py
        return torch.device("npu:0")
    elif device_str == "cuda":
        assert torch.cuda.is_available(), "CUDA not available"
        return torch.device("cuda:0")
    else:
        return torch.device("cpu")


# ===================================================================
# Main
# ===================================================================
TEST_REGISTRY = {
    "falqon_linear": [run_falqon_linear_forward_test, run_falqon_linear_backward_test],
    "linear_attention": [run_sana_linear_attention_test],
    "cross_attention": [run_sana_cross_attention_test],
    "mixffn": [run_sana_mixffn_test],
    "transformer_block": [run_sana_transformer_block_test],
    "falqon_block": [run_sana_falqon_block_test],
    "transformer_forward": [run_sana_transformer_forward_test],
    "training_step": [run_falqon_training_step_test],
    "flow_matching": [run_falqon_flow_matching_test],
    "wgrad_rotation": [run_falqon_wgrad_rotation_test],
    "training_step_rotation": [run_falqon_training_step_rotation_test],
}

ALL_TEST_ORDER = [
    "falqon_linear",
    "linear_attention",
    "cross_attention",
    "mixffn",
    "transformer_block",
    "falqon_block",
    "transformer_forward",
    "training_step",
    "flow_matching",
    "wgrad_rotation",
    "training_step_rotation",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SANA + FALQON Block-INT8 PyTorchSim Test")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "npu", "cpu"],
                        help="Device: cuda (Phase 1), npu (Phase 2 PyTorchSim), cpu")
    parser.add_argument("--tests", type=str, default="all",
                        help="Comma-separated test names or 'all'. "
                             f"Available: {', '.join(ALL_TEST_ORDER)}")
    parser.add_argument("--rank", type=int, default=4, help="FALQON LoRA rank")
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--num_steps", type=int, default=5,
                        help="Number of steps for flow_matching test")
    parser.add_argument("--hadamard_size", type=int, default=32,
                        help="Hadamard matrix size for WGRAD rotation tests (power of 2, matches BLOCK_SIZE)")
    args = parser.parse_args()

    FALQON_RANK = args.rank
    device = get_device(args.device)
    print(f"Device: {device}")
    print(f"FALQON rank: {FALQON_RANK}")
    print(f"Model inner_dim: {INNER_DIM}")

    # Select tests
    if args.tests == "all":
        selected = ALL_TEST_ORDER
    else:
        selected = [t.strip() for t in args.tests.split(",")]
        for t in selected:
            if t not in TEST_REGISTRY:
                print(f"Unknown test: {t}. Available: {', '.join(ALL_TEST_ORDER)}")
                sys.exit(1)

    # Run selected tests
    for test_name in selected:
        for test_fn in TEST_REGISTRY[test_name]:
            if test_fn == run_falqon_flow_matching_test:
                test_fn(device, num_steps=args.num_steps, rtol=args.rtol, atol=args.atol)
            elif test_fn == run_falqon_training_step_rotation_test:
                test_fn(device, hadamard_size=args.hadamard_size, rtol=args.rtol, atol=args.atol)
            else:
                test_fn(device, rtol=args.rtol, atol=args.atol)

    print("\n" + "=" * 60)
    print("ALL SELECTED TESTS PASSED")
    print("=" * 60)
