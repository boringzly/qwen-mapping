"""Train-only local class supervision on the spatial grid of a frozen FLUX.2 VAE."""
import torch
from torch import nn
from torch.nn import functional as F


# The auxiliary reader never sees generated codes during its own parameter updates.
ARMS = ("code_plain", "code_boundary", "code_class", "code_joint")
CLASS_WEIGHT = .2
BOUNDARY_WEIGHT = 4.


def reader():
    # Each 8x8 cell predicts the sixteen class distributions for its original 2x2 subcells.
    return nn.Sequential(nn.Conv2d(32, 96, 1), nn.SiLU(), nn.Conv2d(96, 11 * 16, 1),
                         nn.PixelShuffle(4))


def supervision(histogram):
    """Discard the entire latent cell if any of its 64 native pixels was unlabelled."""
    if histogram.ndim != 4 or histogram.shape[1:] != (11, 256, 256):
        raise ValueError("Expected 2x2 class fractions on a native 512 tile")
    counts = F.avg_pool2d(histogram, 4)
    valid = counts.sum(1, keepdim=True) == 1
    mixed = (counts > 0).sum(1, keepdim=True) > 1
    return histogram, valid.float(), mixed.float()


def class_error(aux, z, hist):
    # NLL at each 2x2 position, averaged back onto each 8x8 code cell.
    logits = aux(z)
    if logits.shape != hist.shape:
        raise ValueError("Class targets are off the decoder grid")
    return F.avg_pool2d(-(hist * F.log_softmax(logits, 1)).sum(1, keepdim=True), 4)


def normalized(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1)


def objective(arm, aux, z, target, masks):
    if arm not in ARMS or target.shape != z.shape or z.shape[1:] != (32, 64, 64):
        raise ValueError("Wrong loss or latent shape")
    hist, valid, mixed = masks
    weights = valid
    if arm in ("code_boundary", "code_joint"):
        weights = valid * (1 + (BOUNDARY_WEIGHT - 1) * mixed)
    error = F.smooth_l1_loss(z, target, reduction="none").mean(1, keepdim=True)
    if arm in ("code_class", "code_joint"):
        if any(p.requires_grad for p in aux.parameters()):
            raise ValueError("Freeze the reader before supervising generated codes")
        error = error + CLASS_WEIGHT * class_error(aux, z, hist)
    return normalized(error, weights)
