"""
Minimal repro: Linear(64, 4) on [1, 64, 64] input.

We suspect the small out-features dim (4) trips up the NPU GEMM template.
"""
import os, sys, copy, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sana_falqon  # noqa: F401 (monkey-patch not needed but harmless)


def main():
    sys.path.append(os.environ.get("PYTORCHSIM_ROOT_PATH", "/workspace/PyTorchSim"))
    import torch_openreg  # noqa
    torch.compiler.is_compiling = lambda: True
    device = torch.device("npu:0")

    torch.manual_seed(0)
    lin_cpu = torch.nn.Linear(64, 4).eval()
    lin_dev = copy.deepcopy(lin_cpu).to(device).eval()

    # Exactly the shape the full test produces going into proj_out
    x_cpu = torch.randn(1, 64, 64)
    x_dev = x_cpu.to(device)

    out_cpu = lin_cpu(x_cpu)

    compiled = torch.compile(lin_dev, dynamic=False)
    out_dev = compiled(x_dev).cpu().float()

    diff = (out_cpu - out_dev).abs().max().item()
    print(f"out shape: {tuple(out_cpu.shape)}  max diff: {diff}")
    if diff > 1e-3:
        print("--- cpu[0, :4] ---")
        print(out_cpu[0, :4])
        print("--- dev[0, :4] ---")
        print(out_dev[0, :4])
        print("--- cpu[0, -4:] ---")
        print(out_cpu[0, -4:])
        print("--- dev[0, -4:] ---")
        print(out_dev[0, -4:])


if __name__ == "__main__":
    main()
