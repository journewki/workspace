"""
Test several Linear shapes to characterize the bug.
"""
import os, sys, copy, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sana_falqon  # noqa


def run_shape(in_feat, out_feat, M, device):
    torch.manual_seed(0)
    lin_cpu = torch.nn.Linear(in_feat, out_feat).eval()
    lin_dev = copy.deepcopy(lin_cpu).to(device).eval()

    x_cpu = torch.randn(1, M, in_feat)
    x_dev = x_cpu.to(device)
    out_cpu = lin_cpu(x_cpu)

    compiled = torch.compile(lin_dev, dynamic=False)
    out_dev = compiled(x_dev).cpu().float().detach()

    diff = (out_cpu.detach() - out_dev).abs()
    # Where are the big errors?
    row_err = diff.view(M, out_feat).max(dim=1).values
    bad_rows = (row_err > 1e-3).nonzero().flatten().tolist()
    bad_tail = bad_rows[-5:] if len(bad_rows) > 5 else bad_rows
    bad_head = bad_rows[:5]
    print(f"M={M:3d} in={in_feat:3d} out={out_feat:3d}: max_diff={diff.max().item():.4g}  "
          f"#bad_rows={len(bad_rows)}  head={bad_head} tail={bad_tail}")


def main():
    sys.path.append(os.environ.get("PYTORCHSIM_ROOT_PATH", "/workspace/PyTorchSim"))
    import torch_openreg  # noqa
    torch.compiler.is_compiling = lambda: True
    device = torch.device("npu:0")

    # Baseline
    run_shape(64, 4, 64, device)
    # Change out dim
    run_shape(64, 8, 64, device)
    run_shape(64, 16, 64, device)
    # Change M
    run_shape(64, 4, 32, device)
    run_shape(64, 4, 128, device)


if __name__ == "__main__":
    main()
