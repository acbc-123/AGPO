from types import SimpleNamespace
from .model import SPFlowNet
import torch

DEFAULT_ARGS = SimpleNamespace(
    nc2p=2,
    num_sp=128,
    down_scale=4,
    weight_const=0.25,
    distance_margin=100,
)

def load_spflownet(checkpoint_path, device='cuda'):
    model = SPFlowNet(DEFAULT_ARGS)
    state = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model

@torch.no_grad()
def predict_flow(model, pc0, pc1):
    """Original SPFlowNet inference: coordinates only, no semantic features."""
    if pc0.dim() == 2:
        pc0 = pc0.unsqueeze(0)
    if pc1.dim() == 2:
        pc1 = pc1.unsqueeze(0)
    flows, _ = model(pc0, pc1, None, None)
    return flows[-1]
