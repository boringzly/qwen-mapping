"""Residual land classification using appearance at one cell, a region, and a tile."""
import torch
from torch import nn
from torch.nn import functional as F


SCALES = (4, 1)


def area_loss(areas, hist):
    """Match class fractions over valid pixels, weighting regions by valid area."""
    if hist.ndim != 4 or hist.shape[1] != 11 or hist.shape[-1] != hist.shape[-2] or hist.shape[-1] % 4:
        raise ValueError("Expected an eleven-class grid divisible into four regions per side")
    losses = []
    for estimate, size in zip(areas, SCALES, strict=True):
        mass = F.adaptive_avg_pool2d(hist, size)
        if mass.shape != estimate.shape:
            raise ValueError("Wrong area grid")
        losses.append(-(mass * estimate.log_softmax(1)).sum() / mass.sum().clamp_min(1e-8))
    return sum(losses) / len(losses)


def summarize(x, size, pooled):
    # The matched control preserves every cell, including in the two extra branches.
    return F.adaptive_avg_pool2d(x, size) if pooled else x


class LandContext(nn.Module):
    """Predict a residual on the unchanged Qwen grid. Never takes a target as input."""
    def __init__(self, pooled):
        super().__init__()
        self.pooled = pooled
        self.project = nn.Sequential(
            nn.BatchNorm2d(2048 + 512 + 32, affine=False),
            nn.Conv2d(2048 + 512 + 32, 72, 1, bias=False), nn.BatchNorm2d(72), nn.SiLU(),
        )
        self.readouts = nn.ModuleList(nn.Conv2d(24, 11, 1) for _ in SCALES)
        self.fuse = nn.Sequential(
            nn.Conv2d(24 + 11 * 2 + 11, 48, 1, bias=False), nn.BatchNorm2d(48),
            nn.SiLU(), nn.Conv2d(48, 11, 1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, frozen, q, s, z):
        b = len(q)
        if (q.shape != (b, 2048, 32, 32) or s.shape != (b, 512, 64, 64)
                or z.shape != (b, 32, 64, 64) or frozen.shape != (b, 11, 256, 256)):
            raise ValueError("Expected the frozen logits and native Qwen, SAM and FLUX grids")
        features = torch.cat((q, F.avg_pool2d(s, 2), F.avg_pool2d(z, 2)), 1)
        local, *branches = self.project(features.contiguous(memory_format=torch.channels_last)).chunk(3, 1)
        levels = [local, F.avg_pool2d(frozen, 8)]
        areas = []
        for x, read, size in zip(branches, self.readouts, SCALES, strict=True):
            scores = read(summarize(x, size, self.pooled))
            levels.append(F.interpolate(scores, (32, 32), mode="bilinear", align_corners=False)
                          if self.pooled else scores)
            areas.append(scores)
        residual = self.fuse(torch.cat(levels, 1))
        return frozen + F.interpolate(residual, (256, 256), mode="bilinear", align_corners=False), areas
