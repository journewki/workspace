"""
Diagnostic for Test 8 B.grad=0 failure.

Checks, after loss.backward():
  - Which B parameters have grad is None vs zero-tensor vs non-zero?
  - Are the B grads all zero, or does a subset get non-zero?
  - Does CPU (torch.compile, same model) produce non-zero B.grads?

Prints a concise summary so we can see the shape of the failure before going
deeper.
"""
import os
import sys
import copy
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sana_falqon as tsf

from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel


def summarize_b_grads(model, label):
    print(f"\n--- {label} ---")
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, tsf.FalqonLinearEmulated):
            g = module.B.grad
            if g is None:
                rows.append((name, "None", 0.0))
            else:
                val = g.abs().sum().item()
                rows.append((name, tuple(g.shape), val))
    n = len(rows)
    n_none = sum(1 for _, _, v in rows if isinstance(rows[0][1], str))
    n_zero = sum(1 for _, s, v in rows if not isinstance(s, str) and v == 0.0)
    n_nonzero = sum(1 for _, s, v in rows if not isinstance(s, str) and v > 0.0)
    print(f"Total B params: {n}.  None={n_none}  zero={n_zero}  nonzero={n_nonzero}")
    # Print first 6 rows detail
    for name, shape, val in rows[:6]:
        print(f"  {name}: shape={shape} |B.grad|_1={val:.6g}")
    if n > 6:
        print(f"  ... {n-6} more")
    return rows


def run_one(device, use_compile, label):
    cfg = tsf.SMALL_SANA_CONFIG
    rank = tsf.FALQON_RANK
    target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    torch.manual_seed(0)
    model = SanaTransformer2DModel(**cfg)
    model.requires_grad_(False)
    model, _ = tsf.convert_to_falqon(model, target_modules, rank)
    model = model.to(device)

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

    fn = torch.compile(model, dynamic=False) if use_compile else model

    for m in model.modules():
        if isinstance(m, tsf.FalqonLinearEmulated):
            if m.B.grad is not None:
                m.B.grad = None

    pred = fn(hidden_states=noisy_input, encoder_hidden_states=enc,
              timestep=timestep, return_dict=False)[0]
    loss = F.mse_loss(pred, target)
    print(f"[{label}] loss={loss.item():.6f}")
    loss.backward()
    summarize_b_grads(model, label)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="npu", choices=["npu", "cpu"])
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    if args.device == "npu":
        sys.path.append(os.environ.get("PYTORCHSIM_ROOT_PATH", "/workspace/PyTorchSim"))
        import torch_openreg  # noqa
        torch.compiler.is_compiling = lambda: True
        device = torch.device("npu:0")
    else:
        device = torch.device("cpu")

    run_one(device, args.compile, f"{args.device}{' +compile' if args.compile else ''}")
