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

    def forward(self, native, global_map, decoded, task, return_features=False):
        local = self.local_features(native)
        if task == "change":
            a, b = local.chunk(2)
            local = self.temporal(torch.cat([(a-b).abs(), (a+b)*.5], dim=1))
        # Broadcast a single shared image across different category queries.
        grid = local.shape[-2:]
        guide = resize(self.global_map(global_map), grid) + resize(self.query(decoded), grid)
        guided = local * (1 + self.gate(guide).tanh())
        features = self.mix(torch.cat([guided, guide], dim=1))
        z = self.readout[task](features)
        if task == "detect":
            # Preserve heatmap cell offsets and normalized extents of old checkpoints.
            residual = resize(z, decoded.shape[-2:])
        else:
            h, w = native.shape[-2:]
            residual = F.pixel_shuffle(z, 2)[..., :h, :w]
        return (residual, features) if return_features else residual


class AdaptiveFusion(nn.Module):
    """A dynamic 1x1 filter for each instruction plus a spatial term for each task."""
    def __init__(self, width):
        super().__init__()
        self.instruction = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU(),
                                         nn.Linear(48, 25))
        self.spatial = nn.ModuleDict({k: nn.Conv2d(25, 1, 1) for k in ("segment", "change", "detect")})
        for layer in [self.instruction[-1], *self.spatial.values()]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features, language, global_logits, task):
        # Compute at local stride, before reading any labels. Zero logits preserve the previous sum.
        weights = self.instruction(language)[:, :, None, None]
        query = (features * weights[:, :24]).sum(1, keepdim=True) / (24 ** .5) + weights[:, 24:]
        confidence = resize(global_logits[:, :1], features.shape[-2:]).sigmoid()
        spatial = self.spatial[task](torch.cat((features, confidence), 1))
        return 2 * (query + spatial).sigmoid()


class SmallHead(nn.Module):
    """Predict centers and extents on the original stride-2 grid, with a detached coarse prior."""
    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(block(29), block(24), nn.Conv2d(24, 5, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, features, coarse, size):
        h, w = size
        prior = resize(coarse.detach(), features.shape[-2:])
        area = prior[:, 3:].sigmoid().prod(1, keepdim=True) * (h*w)
        heat = prior[:, :1] - 1.0 - 2 * (area / 1024).clamp_min(1).log()
        # Offsets are cell-relative, so never interpolate them as a new target.
        extents = prior[:, 3:].clamp(-8, -1)
        init = torch.cat((heat, torch.zeros_like(extents), extents), 1)
        return init + self.refine(torch.cat((features, prior.tanh()), 1))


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
