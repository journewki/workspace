import math
import operator
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch._inductor.decomposition import register_decomposition, decompositions as _inductor_decompositions

aten = torch.ops.aten  # only for @register_decomposition target


def _pair_2d(seq: Sequence[int]) -> Tuple[int, int]:
    if len(seq) == 1:
        v = int(seq[0])
        return v, v
    return int(seq[0]), int(seq[1])


def _int_eq(x, v: int) -> bool:
    try:
        return int(x) == v
    except (TypeError, ValueError):
        return False


def _can_rewrite_pointwise_conv_on_1x1_spatial_to_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    transposed: bool,
    output_padding: Sequence[int],
    groups: int,
) -> bool:
    """
    Whether this ``aten.convolution`` is **exactly** ``F.linear`` on ``[N, C]`` (then reshaped
    to ``[N, C_out, 1, 1]``): 1x1 kernel, spatial size 1x1, ``groups==1``, stride 1, no padding,
    dilation 1 (typical SE line after global pool).

    If True, use ``_apply_pointwise_conv_on_1x1_spatial_as_linear``; if False, keep normal conv.
    """
    if transposed or input.dim() != 4 or weight.dim() != 4:
        return False
    if groups != 1:
        return False
    if not (
        _int_eq(input.shape[2], 1)
        and _int_eq(input.shape[3], 1)
        and _int_eq(weight.shape[2], 1)
        and _int_eq(weight.shape[3], 1)
    ):
        return False

    sh, sw = _pair_2d(stride)
    ph, pw = _pair_2d(padding)
    dh, dw = _pair_2d(dilation)
    if sh != 1 or sw != 1 or ph != 0 or pw != 0 or dh != 1 or dw != 1:
        return False
    if len(output_padding) and any(not _int_eq(o, 0) for o in output_padding):
        return False

    _, cin, _, _ = input.shape
    _, cin_w, _, _ = weight.shape
    try:
        if int(cin_w) != int(cin):
            return False
    except (TypeError, ValueError):
        return False
    return True


def _apply_pointwise_conv_on_1x1_spatial_as_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Same numerics as ``convolution``; call only when ``_can_rewrite_...`` is True."""
    n, cin, _, _ = input.shape
    cout, _, _, _ = weight.shape
    x = input.reshape(n, cin)
    w = weight.reshape(cout, cin)
    return F.linear(x, w, bias).reshape(n, cout, 1, 1)


def _group_conv_cin1_cout1(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    stride: Tuple[int, ...],
    padding: Tuple[int, ...],
    dilation: Tuple[int, ...],
    groups: int,
) -> torch.Tensor:
    """
    Grouped conv with ``Cin//groups == 1`` and ``Cout//groups == 1`` (input ``[N,G,H,W]``, weight ``[G,1,Kh,Kw]``).

    1. Symmetric spatial padding on the input.
    2. For each kernel position ``(kh, kw)``, gather the output grid from the padded tensor and
       multiply by ``weight[:, 0, kh, kw]`` (broadcast over ``N``), then sum over ``(kh, kw)``.

    Note
    ----
    This is not a performance-optimized kernel: it is explicit gather–multiply–accumulate over
    kernel elements. For competitive performance, add a dedicated template (or fused) kernel
    instead of relying on this decomposition.
    """
    # Ensure contiguous NCHW layout — non-contiguous inputs (e.g. channels_last from
    # unflatten+permute in transformer blocks) produce wrong DMA addresses in the MLIR kernel.
    input = input.contiguous()
    n, c_in, _, _ = input.shape
    # PyTorch layout: ``[Cout, Cin/groups, Kh, Kw]`` i.e. ``[G, 1, Kh, Kw]`` here.
    c_out, cin_pg, kh, kw = weight.shape
    g = groups
    assert c_in == g and c_out == g and cin_pg == 1, (c_in, c_out, cin_pg, g)

    sh, sw = _pair_2d(stride)
    ph, pw = _pair_2d(padding)
    d_h, d_w = _pair_2d(dilation)

    # Build padded input with torch.cat instead of F.pad.
    # F.pad is traced through by Inductor, producing DMA accesses at negative DRAM offsets
    # for border kernel positions (e.g. ki=0 with ph>0) — reads from memory before the tensor.
    # torch.cat materialises the zeros as a real contiguous DRAM buffer, keeping all offsets >=0.
    _, _, h_in, w_in = input.shape
    dt, dev = input.dtype, input.device
    if ph > 0:
        zr_h = torch.zeros(n, c_in, ph, w_in, dtype=dt, device=dev)
        x_h = torch.cat([zr_h, input, zr_h], dim=2)
    else:
        x_h = input
    if pw > 0:
        h_padded = x_h.shape[2]
        zr_w = torch.zeros(n, c_in, h_padded, pw, dtype=dt, device=dev)
        x_pad = torch.cat([zr_w, x_h, zr_w], dim=3)
    else:
        x_pad = x_h
    _, _, hp, wp = x_pad.shape

    h_out = (hp - d_h * (kh - 1) - 1) // sh + 1
    w_out = (wp - d_w * (kw - 1) - 1) // sw + 1

    out = torch.zeros(n, g, h_out, w_out, dtype=input.dtype, device=input.device)
    for ki in range(kh):
        rows = torch.arange(h_out, device=input.device, dtype=torch.long) * sh + ki * d_h
        for kj in range(kw):
            cols = torch.arange(w_out, device=input.device, dtype=torch.long) * sw + kj * d_w
            sub = x_pad[:, :, rows[:, None], cols[None, :]]
            wgk = weight[:, 0, ki, kj].reshape(1, g, 1, 1)
            out = out + sub * wgk

    if bias is not None:
        out = out + bias.reshape(1, g, 1, 1)
    return out


@register_decomposition(aten.convolution.default)
def decompose_convolution(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Union[torch.Tensor, None],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    transposed: bool,
    output_padding: Sequence[int],
    groups: Union[int, torch.SymInt],
):
    """
    1. Pointwise 1x1 on spatial 1x1 (groups==1): rewrite to F.linear so backends
       that struggle with tiny spatial convs (e.g. SE after AdaptiveAvgPool2d(1)) see
       aten.mm / linear lowering instead.

    2. Grouped conv when Cin//groups == Cout//groups == 1: _group_conv_cin1_cout1.

    Otherwise returns NotImplemented (Inductor uses the default aten.convolution).

    Note
    ----
    The grouped path is not performance-optimized; it exists for correctness experiments.
    """
    try:
        gcount = operator.index(groups)
    except (TypeError, ValueError):
        return NotImplemented

    if _can_rewrite_pointwise_conv_on_1x1_spatial_to_linear(
        input,
        weight,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        gcount,
    ):
        return _apply_pointwise_conv_on_1x1_spatial_as_linear(input, weight, bias)

    # groups==1, non-1x1 spatial: keep default aten.convolution (plain conv).
    if gcount == 1:
        return NotImplemented

    cin = input.shape[1]
    cout = weight.shape[0]
    cin_pg = cin // gcount
    cout_pg = cout // gcount
    supported = (
        not transposed
        and cin % gcount == 0
        and cout % gcount == 0
        and cin_pg == 1
        and cout_pg == 1
        and weight.shape[1] == 1
    )
    if not supported:
        raise NotImplementedError(
            "PyTorchSim aten.convolution decomposition supports grouped conv only when "
            "Cin//groups == 1 and Cout//groups == 1 (i.e. per-group Cin and Cout are 1). "
            "For general group convolution, use the default kernel or a dedicated template kernel."
        )
    return _group_conv_cin1_cout1(
        input,
        weight,
        bias,
        tuple(stride),
        tuple(padding),
        tuple(dilation),
        gcount,
    )

def _conv_grad_input(
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    input_shape: Tuple[int, ...],
    padding: Tuple[int, int],
    dilation: Tuple[int, int],
    groups: int,
) -> torch.Tensor:
    """
    Compute grad_input for a stride=1 convolution without any tensor flip.

    Equivalent to conv_transpose2d(grad_output, weight, stride=1, padding=p).

    Key insight: conv_transpose = conv(pad(go, K-1-p), flip(w)).
    Instead of flipping w (which generates negative DMA strides in MLIR), we pad
    grad_output with full_p = K-1-p and access weight at the reversed kernel index
    (Kh-1-ki, Kw-1-kj), which is a plain scalar index — no negative stride.

    For each kernel position (ki, kj):
        patch  = go_padded[:, :, ki:ki+H, kj:kj+W]          # simple slice
        wg_kij = weight[g_slice, :, Kh-1-ki, Kw-1-kj]       # reversed index, no flip
        contrib[n, cin, h, w] = sum_cout(patch[n, cout, h, w] * wg_kij[cout, cin])
    """
    N, C_in, H_in, W_in = input_shape
    C_out = weight.shape[0]
    cin_per_g = weight.shape[1]
    Kh, Kw = weight.shape[2], weight.shape[3]
    cout_per_g = C_out // groups
    full_ph = dilation[0] * (Kh - 1) - padding[0]
    full_pw = dilation[1] * (Kw - 1) - padding[1]

    # Build the padded buffer via torch.cat so Inductor materialises it as a real
    # contiguous DRAM buffer (unlike F.pad which Inductor traces through, producing
    # DMA addresses that can be negative or past-end for border filter positions).
    H_go = grad_output.shape[2]
    W_go = grad_output.shape[3]
    dt, dev = grad_output.dtype, grad_output.device
    if full_ph > 0:
        zr_h = torch.zeros(N, C_out, full_ph, W_go, dtype=dt, device=dev)
        go_h = torch.cat([zr_h, grad_output, zr_h], dim=2)
    else:
        go_h = grad_output
    if full_pw > 0:
        H_tmp = H_go + 2 * full_ph if full_ph > 0 else H_go
        zr_w = torch.zeros(N, C_out, H_tmp, full_pw, dtype=dt, device=dev)
        go_pad = torch.cat([zr_w, go_h, zr_w], dim=3)
    else:
        go_pad = go_h

    kij_results = []
    NHW = N * H_in * W_in
    for ki in range(Kh):
        for kj in range(Kw):
            # Plain slice into padded grad_output — no flip, no negative stride
            patch = go_pad[:, :, ki:ki + H_in, kj:kj + W_in]   # [N, C_out, H_in, W_in]
            # Use REVERSED kernel indices to avoid weight.flip()
            ri, rj = Kh - 1 - ki, Kw - 1 - kj

            # Batched matmul over groups (eliminates Python for-loop over g)
            # patch: [N, C_out, H_in, W_in] → [N, groups, cout_per_g, H_in*W_in]
            #      → permute to [groups, cout_per_g, N, H_in*W_in]
            #      → reshape to [groups, cout_per_g, N*H_in*W_in]
            patch_g = patch.reshape(N, groups, cout_per_g, H_in * W_in)
            patch_g = patch_g.permute(1, 2, 0, 3).reshape(groups, cout_per_g, NHW).contiguous()
            # [groups, cout_per_g, N*H*W]

            # weight[:, :, ri, rj]: [C_out, cin_per_g] → [groups, cout_per_g, cin_per_g]
            # .contiguous() forces clean strides for MLIR codegen
            w_kij = weight[:, :, ri, rj].reshape(groups, cout_per_g, cin_per_g).contiguous()
            # Transpose to [groups, cin_per_g, cout_per_g]
            w_kij_t = w_kij.permute(0, 2, 1).contiguous()

            # bmm: [groups, cin_per_g, cout_per_g] @ [groups, cout_per_g, N*H*W]
            #    → [groups, cin_per_g, N*H*W]
            contrib = torch.bmm(w_kij_t, patch_g)  # [groups, cin_per_g, N*H*W]

            # Reshape back to [N, C_in, H_in, W_in]:
            # [groups, cin_per_g, N, H_in, W_in] → permute → [N, groups, cin_per_g, H_in, W_in]
            contrib = contrib.reshape(groups, cin_per_g, N, H_in, W_in)
            contrib = contrib.permute(2, 0, 1, 3, 4).reshape(N, C_in, H_in, W_in).contiguous()
            # [N, C_in, H_in, W_in]

            kij_results.append(contrib)

    # Sum over all Kh*Kw positions (no in-place ops, no flip)
    result = kij_results[0]
    for t in kij_results[1:]:
        result = result + t
    return result


def _conv_backward_weight(
    input: torch.Tensor,
    grad_output: torch.Tensor,
    weight_shape: Tuple[int, ...],
    stride: Tuple[int, int],
    padding: Tuple[int, int],
    dilation: Tuple[int, int],
    groups: int,
) -> torch.Tensor:
    """
    Compute grad_weight via gather + matmul (no in-place ops).

    For each kernel position (ki, kj):
      1. Gather the input patch using arange + _unsafe_index (same as forward).
      2. For each group: mm(grad_flat, patch_flat^T) → [cout_pg, cin_pg].
      3. Collect all results into a list, stack and reshape to weight_shape.
    """
    N = input.shape[0]
    C_out, cin_per_g, Kh, Kw = weight_shape
    cout_per_g = C_out // groups
    H_out = grad_output.shape[2]
    W_out = grad_output.shape[3]

    # Build padded buffer via torch.cat to force materialisation as a real DRAM buffer.
    # Same reasoning as go_pad in _conv_grad_input: prevents Inductor from tracing
    # through F.pad and producing DMA addresses that are OOB for border kernel positions.
    N_x, C_in_x, H_in_real, W_in_real = input.shape
    dt_x, dev_x = input.dtype, input.device
    ph, pw = padding[0], padding[1]
    if ph > 0:
        zr_h = torch.zeros(N_x, C_in_x, ph, W_in_real, dtype=dt_x, device=dev_x)
        x_h = torch.cat([zr_h, input, zr_h], dim=2)
    else:
        x_h = input
    if pw > 0:
        H_tmp = H_in_real + 2 * ph if ph > 0 else H_in_real
        zr_w = torch.zeros(N_x, C_in_x, H_tmp, pw, dtype=dt_x, device=dev_x)
        x_pad = torch.cat([zr_w, x_h, zr_w], dim=3)
    else:
        x_pad = x_h

    # Precompute grad_output reshaped for batched matmul over groups
    # grad_output: [N, C_out, H_out, W_out]
    # → [N, groups, cout_per_g, H_out*W_out] → [groups, cout_per_g, N, H_out*W_out]
    # → [groups, cout_per_g, N*H_out*W_out]
    NHW_out = N * H_out * W_out
    go_g = grad_output.reshape(N, groups, cout_per_g, H_out * W_out)
    go_g = go_g.permute(1, 2, 0, 3).reshape(groups, cout_per_g, NHW_out).contiguous()
    # [groups, cout_per_g, N*H_out*W_out]

    C_in = groups * cin_per_g

    # Build results per (ki, kj) position — no in-place writes
    kij_results = []  # each entry: [C_out, cin_per_g]
    for ki in range(Kh):
        rows = torch.arange(H_out, device=input.device, dtype=torch.long) * stride[0] + ki * dilation[0]
        for kj in range(Kw):
            cols = torch.arange(W_out, device=input.device, dtype=torch.long) * stride[1] + kj * dilation[1]
            patch = x_pad[:, :, rows[:, None], cols[None, :]]  # [N, C_in, H_out, W_out]

            # Batched matmul over groups (eliminates Python for-loop over g)
            # patch: [N, C_in, H_out, W_out] → [N, groups, cin_per_g, H_out*W_out]
            #      → [groups, cin_per_g, N, H_out*W_out] → [groups, cin_per_g, N*H_out*W_out]
            patch_g = patch.reshape(N, groups, cin_per_g, H_out * W_out)
            patch_g = patch_g.permute(1, 2, 0, 3).reshape(groups, cin_per_g, NHW_out).contiguous()
            # [groups, cin_per_g, N*H_out*W_out]

            # Transpose patch: [groups, N*H_out*W_out, cin_per_g]
            patch_g_t = patch_g.permute(0, 2, 1).contiguous()

            # bmm: [groups, cout_per_g, N*H*W] @ [groups, N*H*W, cin_per_g]
            #    → [groups, cout_per_g, cin_per_g]
            gw = torch.bmm(go_g, patch_g_t)  # [groups, cout_per_g, cin_per_g]

            # Reshape to [C_out, cin_per_g]
            kij_results.append(gw.reshape(C_out, cin_per_g))

    # Stack over kernel positions: [Kh*Kw, C_out, cin_per_g]
    # Then reshape + permute to [C_out, cin_per_g, Kh, Kw]
    return torch.stack(kij_results, dim=0).reshape(Kh, Kw, C_out, cin_per_g).permute(2, 3, 0, 1)


# PyTorch 2.11 registers a GPU-only decomposition for convolution_backward that returns
# NotImplemented for non-GPU devices (like NPU).  Remove it so our full decomposition takes over.
_inductor_decompositions.pop(aten.convolution_backward.default, None)


@register_decomposition(aten.convolution_backward.default)
def decompose_convolution_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    bias_sizes: Optional[Sequence[int]],
    stride: Sequence[int],
    padding: Sequence[int],
    dilation: Sequence[int],
    transposed: bool,
    output_padding: Sequence[int],
    groups: Union[int, torch.SymInt],
    output_mask: Sequence[bool],
):
    """
    Decompose aten.convolution_backward into supported primitives.

    grad_input:  conv_transpose expressed as regular conv2d with flipped weight (stride=1 only;
                 stride>1 not yet supported).
    grad_weight: gather (arange + _unsafe_index) per kernel position + mm per group.
    grad_bias:   sum over N, H, W (dims 0, 2, 3).
    """
    if transposed:
        raise NotImplementedError(
            "PyTorchSim decompose_convolution_backward: transposed=True (i.e. backward through "
            "ConvTranspose2d) is not yet supported."
        )

    try:
        gcount = operator.index(groups)
    except (TypeError, ValueError):
        return NotImplemented

    stride = tuple(stride)
    padding = tuple(padding)
    dilation = tuple(dilation)
    output_padding = tuple(output_padding)

    need_gi, need_gw, need_gb = output_mask
    grad_input = grad_weight = grad_bias = None

    # --- grad_bias ---
    if need_gb and bias_sizes:
        grad_bias = grad_output.sum([0, 2, 3])

    # --- grad_input ---
    if need_gi:
        if stride != (1, 1):
            raise NotImplementedError(
                f"PyTorchSim decompose_convolution_backward: grad_input with stride={stride} "
                "is not yet supported (only stride=(1,1) is implemented)."
            )
        grad_input = _conv_grad_input(
            grad_output, weight,
            (input.shape[0], input.shape[1], input.shape[2], input.shape[3]),
            padding, dilation, gcount,
        )

    # --- grad_weight ---
    if need_gw:
        grad_weight = _conv_backward_weight(
            input, grad_output,
            (weight.shape[0], weight.shape[1], weight.shape[2], weight.shape[3]),
            stride, padding, dilation, gcount,
        )

    return grad_input, grad_weight, grad_bias


@register_decomposition(aten._native_multi_head_attention.default)
def decompose_native_multi_head_attention(
    query,
    key,
    value,
    embed_dim: int,
    num_heads: int,
    qkv_weight,
    qkv_bias,
    proj_weight,
    proj_bias,
    mask=None,
    need_weights: bool = False,
):
    """
    Decompose _native_multi_head_attention into scaled_dot_product_attention operations.

    Based on F.scaled_dot_product_attention and nn.MultiheadAttention implementation:
    1. QKV projection (if needed - but query/key/value may already be projected)
    2. Reshape to multi-head format
    3. Scaled dot product: Q @ K^T / sqrt(head_dim)
    4. Softmax
    5. Attention @ V
    6. Reshape back and output projection
    """
    head_dim = embed_dim // num_heads
    scale_factor = 1.0 / math.sqrt(head_dim)

    # Get input shapes - assuming [batch, seq_len, embed_dim] format
    query_shape = query.shape
    if len(query_shape) == 3:
        # [batch, seq_len, embed_dim] format
        batch_size = query_shape[0]
        seq_len = query_shape[1]
    elif len(query_shape) == 2:
        # [seq_len, embed_dim] -> add batch dimension
        batch_size = 1
        seq_len = query_shape[0]
        query = query.unsqueeze(0)  # [1, seq_len, embed_dim]
        key = key.unsqueeze(0)
        value = value.unsqueeze(0)
    else:
        # Fallback: assume first dim is batch, second is seq_len
        batch_size = query_shape[0] if len(query_shape) > 0 else 1
        seq_len = query_shape[1] if len(query_shape) > 1 else query_shape[0]

    # Step 1: QKV projection (if query/key/value are not already projected)
    # In many cases, query/key/value are already projected, so we check if qkv_weight is used
    # For now, assume they might need projection
    # Note: In practice, _native_multi_head_attention often receives already projected inputs

    # Reshape for projection: [batch, seq_len, embed_dim] -> [batch*seq_len, embed_dim]
    if len(query.shape) == 3:
        query_flat = query.view(-1, embed_dim)
        key_flat = key.view(-1, embed_dim)
        value_flat = value.view(-1, embed_dim)
    else:
        query_flat = query
        key_flat = key
        value_flat = value

    # QKV projection using qkv_weight and qkv_bias
    # Check if GQA (Grouped Query Attention) is used
    # Standard MHA: qkv_weight shape = [3*embed_dim, embed_dim]
    # GQA: qkv_weight shape = [embed_dim + 2*kv_embed_dim, embed_dim] where kv_embed_dim < embed_dim
    qkv_weight_total = qkv_weight.shape[0]

    # Determine if GQA: if qkv_weight is not exactly 3*embed_dim, it might be GQA
    if qkv_weight_total == 3 * embed_dim:
        # Standard MHA: split equally
        qkv_weight_q, qkv_weight_k, qkv_weight_v = torch.split(qkv_weight, embed_dim, dim=0)
        if qkv_bias is not None:
            qkv_bias_q, qkv_bias_k, qkv_bias_v = torch.split(qkv_bias, embed_dim, dim=0)
        else:
            qkv_bias_q = qkv_bias_k = qkv_bias_v = None
        kv_embed_dim = embed_dim
        kv_heads = num_heads
    else:
        # GQA: Q has embed_dim, K and V share the rest
        # Assume Q = embed_dim, K = V = (qkv_weight_total - embed_dim) / 2
        q_dim = embed_dim
        kv_dim = (qkv_weight_total - embed_dim) // 2
        qkv_weight_q = qkv_weight[:q_dim]
        qkv_weight_k = qkv_weight[q_dim:q_dim + kv_dim]
        qkv_weight_v = qkv_weight[q_dim + kv_dim:]
        if qkv_bias is not None:
            qkv_bias_q = qkv_bias[:q_dim]
            qkv_bias_k = qkv_bias[q_dim:q_dim + kv_dim]
            qkv_bias_v = qkv_bias[q_dim + kv_dim:]
        else:
            qkv_bias_q = qkv_bias_k = qkv_bias_v = None
        kv_embed_dim = kv_dim
        kv_heads = kv_embed_dim // head_dim  # Number of KV heads

    # Project Q, K, V
    q = torch.nn.functional.linear(query_flat, qkv_weight_q, qkv_bias_q)
    k = torch.nn.functional.linear(key_flat, qkv_weight_k, qkv_bias_k)
    v = torch.nn.functional.linear(value_flat, qkv_weight_v, qkv_bias_v)

    # Reshape back: [batch*seq_len, embed_dim] -> [batch, seq_len, embed_dim]
    q = q.view(batch_size, seq_len, embed_dim)
    k = k.view(batch_size, seq_len, kv_embed_dim)
    v = v.view(batch_size, seq_len, kv_embed_dim)

    # Step 2: Reshape to multi-head format
    # [batch, seq_len, embed_dim] -> [batch, seq_len, num_heads, head_dim]
    q = q.view(batch_size, seq_len, num_heads, head_dim)
    k = k.view(batch_size, seq_len, kv_heads, head_dim)
    v = v.view(batch_size, seq_len, kv_heads, head_dim)

    # Transpose to [batch, num_heads, seq_len, head_dim] for bmm
    q = q.transpose(1, 2)  # [batch, num_heads, seq_len, head_dim]
    k = k.transpose(1, 2)  # [batch, kv_heads, seq_len, head_dim]
    v = v.transpose(1, 2)  # [batch, kv_heads, seq_len, head_dim]

    # GQA: If key/value have fewer heads, repeat them to match query heads
    if kv_heads < num_heads:
        repeat_factor = num_heads // kv_heads
        k = k.repeat_interleave(repeat_factor, dim=1)  # [batch, num_heads, seq_len, head_dim]
        v = v.repeat_interleave(repeat_factor, dim=1)  # [batch, num_heads, seq_len, head_dim]

    # Step 3: Scaled dot product attention
    # Scale Q
    q_scaled = q * scale_factor

    # Q @ K^T: [batch, num_heads, seq_len, head_dim] @ [batch, num_heads, head_dim, seq_len]
    # -> [batch, num_heads, seq_len, seq_len]
    k_transposed = k.transpose(-2, -1)  # [batch, num_heads, head_dim, seq_len]
    scores = torch.matmul(q_scaled, k_transposed)  # [batch, num_heads, seq_len, seq_len]

    # Step 4: Apply mask if provided
    if mask is not None:
        if mask.dtype == torch.bool:
            attn_bias.masked_fill_(mask.logical_not(), float("-inf"))
        else:
            attn_bias = mask + attn_bias

    # Step 5: Softmax along the last dimension (seq_len dimension)
    attn_weights = F.softmax(scores, dim=-1)  # [batch, num_heads, seq_len, seq_len]

    # Step 6: Attention @ V
    # [batch, num_heads, seq_len, seq_len] @ [batch, num_heads, seq_len, head_dim]
    # -> [batch, num_heads, seq_len, head_dim]
    attn_output = torch.matmul(attn_weights, v)

    # Step 7: Reshape back to [batch, seq_len, embed_dim]
    attn_output = attn_output.transpose(1, 2)  # [batch, seq_len, num_heads, head_dim]
    attn_output = attn_output.contiguous().view(batch_size, seq_len, embed_dim)

    # Step 8: Output projection
    attn_output_flat = attn_output.view(-1, embed_dim)
    output = torch.nn.functional.linear(attn_output_flat, proj_weight, proj_bias)
    output = output.view(batch_size, seq_len, embed_dim)

    if need_weights:
        # Return attention weights: [batch, num_heads, seq_len, seq_len] -> [batch, seq_len, seq_len]
        attn_weights_mean = attn_weights.mean(dim=1)  # Average over heads
        return output, attn_weights_mean
    else:
        return (output, None)