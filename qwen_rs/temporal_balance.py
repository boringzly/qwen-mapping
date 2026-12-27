"""Positive BCE weight ablation. The decoder and inference threshold are unchanged."""
import torch
from torch.nn import functional as F

from qwen_rs.specialist import objective

ARMS = ("control", "equal", "sparse", "local")


def positive_weight(gold, arm):
    """Gold is at stride 2. A 64-cell square spans 128 native training pixels."""
    if arm not in ARMS or gold.ndim != 3 or not gold.is_floating_point():
        raise ValueError("Expected stride-two targets [N,H,W] and known mode")
    if arm in ("control", "equal"):
        return gold.new_tensor(5. if arm == "control" else 1.)
    if arm == "sparse":
        fraction = gold.mean((1, 2), keepdim=True)
    else:
        if gold.shape[1] % 64 or gold.shape[2] % 64:
            raise ValueError("Incomplete local blocks")
        mean = F.avg_pool2d(gold[:, None], 64, stride=64)
        fraction = F.interpolate(mean, gold.shape[-2:], mode="nearest")[:, 0]
    return torch.where(fraction <= .01, 5., 1.)


def balanced_objective(logits, gold, arm):
    if logits.ndim != 4 or logits.shape[1] != 1 or logits[:, 0].shape != gold.shape:
        raise ValueError("Inconsistent binary masks")
    if arm == "control":
        return objective(logits, gold)
    g = gold.float()
    z = logits[:, 0]
    bce = F.binary_cross_entropy_with_logits(z, g, pos_weight=positive_weight(g, arm))
    p = z.sigmoid()
    mass = g.sum((1, 2))
    dice = 1 - (2*(p*g).sum((1, 2))+1)/(p.sum((1, 2))+mass+1)
    return bce + .6*(dice*(mass > 0)).sum()/(mass > 0).sum().clamp_min(1)
