"""Local features from the original RGB grid plus instruction-conditioned global features."""
import torch
from torch import nn
from torch.nn import functional as F

from .diagnostics import boundaries


def resize(x, size):
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def block(channels, stride=1):
    return nn.Sequential(nn.Conv2d(channels, 24, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(6, 24), nn.GELU())


class NativeFusion(nn.Module):
    """One shared local encoder. Keep each RGB subpixel, including odd right/bottom edges."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), block(12))
        self.context = nn.Sequential(block(24, 2), block(24))
        self.temporal = nn.Sequential(nn.Conv2d(48, 24, 1), nn.GroupNorm(6, 24), nn.GELU())
        self.global_map = nn.Conv2d(64, 24, 1)
        self.query = nn.Conv2d(16, 24, 1)
        self.gate = nn.Conv2d(24, 24, 1)
        self.mix = block(48)
        self.readout = nn.ModuleDict({task: nn.Conv2d(24, 5 if task == "detect" else 4, 1)
                                      for task in ("segment", "change", "detect")})
        for layer in self.readout.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def local_features(self, native):
        h, w = native.shape[-2:]
        rgb = native.float()/127.5 - 1
        fine = self.stem(F.pad(rgb, (0, w % 2, 0, h % 2), mode="replicate"))
        return fine + resize(self.context(fine), fine.shape[-2:])

    def forward(self, native, global_map, decoded, task):
        local = self.local_features(native)
        if task == "change":
            a, b = local.chunk(2)
            local = self.temporal(torch.cat([(a-b).abs(), (a+b)*.5], dim=1))
        # Broadcast a single shared image across different category queries.
        grid = local.shape[-2:]
        guide = resize(self.global_map(global_map), grid) + resize(self.query(decoded), grid)
        guided = local * (1 + self.gate(guide).tanh())
        z = self.readout[task](self.mix(torch.cat([guided, guide], dim=1)))
        if task == "detect":
            # Preserve heatmap cell offsets and normalized extents of old checkpoints.
            return resize(z, decoded.shape[-2:])
        h, w = native.shape[-2:]
        return F.pixel_shuffle(z, 2)[..., :h, :w]


def focus_loss(logits, target, task):
    """Valid-only narrow boundary band or positive small-change pixels plus their surroundings."""
    valid = target >= 0
    gold = target > 0
    if task == "segment":
        band = boundaries(gold[0, 0], valid[0, 0])[None, None]
    else:
        band = gold & (100*gold.sum() <= valid.sum())
    near = (F.max_pool2d(band.float(), 5, 1, 2) > 0) & valid
    loss = F.binary_cross_entropy_with_logits(logits, gold.float(), reduction="none")
    return (loss * near).sum() / near.sum().clamp_min(1)
