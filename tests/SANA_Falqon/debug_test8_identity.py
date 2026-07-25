"""
Confirm hypothesis: trainable list captured before .to(device) holds stale
CPU Parameter objects; module.B after .to(device) is a *different* object.
"""
import os, sys, torch, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sana_falqon as tsf
from diffusers.models.transformers.sana_transformer import SanaTransformer2DModel


def main():
    sys.path.append(os.environ.get("PYTORCHSIM_ROOT_PATH", "/workspace/PyTorchSim"))
    import torch_openreg  # noqa
    torch.compiler.is_compiling = lambda: True
    device = torch.device("npu:0")

    cfg = tsf.SMALL_SANA_CONFIG
    torch.manual_seed(0)
    model = SanaTransformer2DModel(**cfg)
    model.requires_grad_(False)
    model, _ = tsf.convert_to_falqon(model, ["to_q", "to_k", "to_v", "to_out.0"], tsf.FALQON_RANK)

    pre = [p for p in model.parameters() if p.requires_grad]
    first_pre = pre[0]
    print(f"Pre-.to device: {first_pre.device}  id={id(first_pre)}")

    # Find corresponding module.B pre-move
    first_mod = None
    for m in model.modules():
        if isinstance(m, tsf.FalqonLinearEmulated):
            first_mod = m
            break
    print(f"Pre module.B  : device={first_mod.B.device}  id={id(first_mod.B)}")
    print(f"Same object as pre[0]? {first_mod.B is first_pre}")

    model = model.to(device)

    post = [p for p in model.parameters() if p.requires_grad]
    first_post = post[0]
    print(f"\nPost-.to device: {first_post.device}  id={id(first_post)}")
    print(f"Post module.B  : device={first_mod.B.device}  id={id(first_mod.B)}")
    print(f"Same trainable object pre vs post? {first_pre is first_post}")
    print(f"Stale 'trainable[0]' is same as current module.B? {first_pre is first_mod.B}")


if __name__ == "__main__":
    main()
