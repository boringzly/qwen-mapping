"""Palette guidance from the frozen multiscale classifier, before residual map generation."""
import torch
from torch.nn import functional as F

from .palette_guidance import condition

ARMS = ("path_soft", "path_hard")


def conditions(scores, anchors, latent, vision):
    """Hold the patch fixed. Change only the prior code at each 8x8 cell."""
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite semantic guide")
    base, patch = condition("center_sharp", {"centered":scores}, anchors, latent, vision)
    # Each of the sixteen 2x2 subcells contributes its own top class, including class zero.
    winner = torch.zeros_like(scores).scatter_(1, scores.argmax(1, keepdim=True), 1.)
    hard = F.conv2d(F.avg_pool2d(winner,4), anchors.T[:,:,None,None])
    return {ARMS[0]:(base,patch), ARMS[1]:(hard,patch)}
