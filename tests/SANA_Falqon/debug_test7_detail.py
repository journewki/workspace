"""Inspect what the NPU produces for Linear(64,4)."""
import os, sys, copy, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sana_falqon  # noqa


def main():
    sys.path.append(os.environ.get("PYTORCHSIM_ROOT_PATH", "/workspace/PyTorchSim"))
    import torch_openreg  # noqa
    torch.compiler.is_compiling = lambda: True
    device = torch.device("npu:0")

    torch.manual_seed(0)
    lin_cpu = torch.nn.Linear(64, 4).eval()
    lin_dev = copy.deepcopy(lin_cpu).to(device).eval()

    x_cpu = torch.randn(1, 64, 64)
    x_dev = x_cpu.to(device)
    out_cpu = lin_cpu(x_cpu).detach()

    compiled = torch.compile(lin_dev, dynamic=False)
    out_dev = compiled(x_dev).cpu().float().detach()

    print("Weight:\n", lin_cpu.weight)
    print("Bias:\n", lin_cpu.bias)
    print("CPU first row:", out_cpu[0, 0])
    print("DEV first row:", out_dev[0, 0])
    diff0 = (out_cpu - out_dev).reshape(64, 4)
    print("\nPer-row L_inf error:")
    for i in range(0, 64, 4):
        errs = diff0[i:i+4].abs().max(dim=1).values.tolist()
        print(f"  rows {i:2d}..{i+3:2d}: {errs}")

    # What if we check if DEV output equals bias replicated?
    bias = lin_cpu.bias.detach()
    matches_bias = (out_dev[0] - bias).abs().max(dim=1).values < 1e-4
    print(f"\n# rows whose DEV output == bias only: {matches_bias.sum().item()} / 64")
    print(f"Row indices matching bias: {matches_bias.nonzero().flatten().tolist()}")


if __name__ == "__main__":
    main()
