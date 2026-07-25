"""
Debug probe for Test 7 (transformer_forward) failure.

Strategy: run the full-model forward up to various cut points and compare
CPU vs NPU, to find where divergence starts.

Each probe compiles the model with a monkey-patched forward that returns an
intermediate tensor, so we can bisect:
  1) patch_embed output
  2) + time_embed / caption path
  3) + 1 transformer block
  4) + all transformer blocks
  5) + norm_out
  6) + proj_out
  7) + unpatchify (full model)
"""
import os
import sys
import copy
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Import test file to get monkey-patch of SanaTransformerBlock
import test_sana_falqon as tsf

from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel


def run_probe(stage, device):
    cfg = tsf.SMALL_SANA_CONFIG
    base = SanaTransformer2DModel(**cfg).eval()
    cpu_model = copy.deepcopy(base).eval()
    dev_model = base.to(device).eval()

    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    batch = 1
    h = w = cfg["sample_size"]
    in_ch = cfg["in_channels"]
    enc_seq = 16
    latent_cpu = torch.randn(batch, in_ch, h, w, generator=g)
    enc_cpu = torch.randn(batch, enc_seq, cfg["caption_channels"], generator=g)
    timestep_cpu = torch.tensor([500.0])

    def make_stage_fn(model, stage):
        def fn(hidden_states, encoder_hidden_states, timestep):
            # Replicate SanaTransformer2DModel.forward up to the chosen cut.
            batch_size, num_channels, height, width = hidden_states.shape
            p = model.config.patch_size
            pH = height // p
            pW = width // p

            hidden_states = model.patch_embed(hidden_states)
            if stage == "patch_embed":
                return hidden_states

            timestep_, embedded_timestep = model.time_embed(
                timestep, batch_size=batch_size, hidden_dtype=hidden_states.dtype
            )
            encoder_hidden_states = model.caption_projection(encoder_hidden_states)
            encoder_hidden_states = encoder_hidden_states.view(batch_size, -1, hidden_states.shape[-1])
            encoder_hidden_states = model.caption_norm(encoder_hidden_states)
            if stage == "caption":
                return encoder_hidden_states
            if stage == "timestep":
                return timestep_

            for i, block in enumerate(model.transformer_blocks):
                hidden_states = block(
                    hidden_states, None, encoder_hidden_states, None,
                    timestep_, pH, pW,
                )
                if stage == f"block{i}":
                    return hidden_states

            if stage == "blocks":
                return hidden_states

            hidden_states = model.norm_out(hidden_states, embedded_timestep, model.scale_shift_table)
            if stage == "norm_out":
                return hidden_states

            hidden_states = model.proj_out(hidden_states)
            if stage == "proj_out":
                return hidden_states

            hidden_states = hidden_states.reshape(
                batch_size, pH, pW, p, p, -1,
            )
            hidden_states = hidden_states.permute(0, 5, 1, 3, 2, 4)
            out = hidden_states.reshape(batch_size, -1, pH * p, pW * p)
            return out
        return fn

    # CPU reference
    cpu_fn = make_stage_fn(cpu_model, stage)
    out_cpu = cpu_fn(latent_cpu, enc_cpu, timestep_cpu)

    # NPU
    latent_dev = latent_cpu.to(device)
    enc_dev = enc_cpu.to(device)
    ts_dev = timestep_cpu.to(device)

    dev_fn = make_stage_fn(dev_model, stage)
    dev_compiled = torch.compile(dev_fn, dynamic=False)
    out_dev = dev_compiled(latent_dev, enc_dev, ts_dev)

    out_cpu_f = out_cpu.detach().cpu().float()
    out_dev_f = out_dev.detach().cpu().float()
    diff = (out_cpu_f - out_dev_f).abs().max().item()
    status = "PASS" if diff < 1e-3 else "FAIL"
    print(f"[{status}] stage={stage:12s} shape={tuple(out_cpu_f.shape)} max_diff={diff:.6g}")
    return diff


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="npu")
    p.add_argument("--stage", required=True)
    args = p.parse_args()

    if args.device == "npu":
        sys.path.append(os.environ.get("PYTORCHSIM_ROOT_PATH", "/workspace/PyTorchSim"))
        import torch_openreg  # noqa: F401
        torch.compiler.is_compiling = lambda: True
        device = torch.device("npu:0")
    else:
        device = torch.device(args.device)

    run_probe(args.stage, device)
