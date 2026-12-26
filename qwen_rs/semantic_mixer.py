"""Adaptive sampling of Qwen + SAM semantics on the native RGB / FLUX feature grid."""
import torch
from torch import nn
from torch.nn import functional as F


MODES = ("mix_fixed", "mix_tile", "mix_local")
MAX_CELLS = 1.5  # stride 8, hence at most 12 input pixels per axis


def sample_semantics(features, xy):
    """xy is a source displacement in grid cells, positive right/down, no wrap."""
    b, _, h, w = features.shape
    if xy.shape != (b, 2, h, w):
        raise ValueError("Expected one horizontal and vertical offset per grid cell")
    y = (torch.arange(h, device=xy.device, dtype=xy.dtype) + .5) * (2. / h) - 1
    x = (torch.arange(w, device=xy.device, dtype=xy.dtype) + .5) * (2. / w) - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx + xy[:, 0] * (2. / w), yy + xy[:, 1] * (2. / h)), -1)
    return F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=False)


class SemanticMixer(nn.Module):
    """Keep the measurement grid fixed. Only sample the semantic branch at new locations."""

    def __init__(self, dual, mode):
        super().__init__()
        if mode not in MODES or dual.sam.mode != "dual":
            raise ValueError("Expected the dual SAM decoder and a supported sampling mode")
        self.mode = mode
        self.dual = dual
        self.mix = nn.Sequential(
            nn.Conv2d(80 + 32 + 32, 64, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            nn.Conv2d(64, 34, 1),
        )
        # All three arms start exactly at the original logits, including border pixels.
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def displacement(self, raw):
        if self.mode == "mix_fixed":
            return raw * 0  # matched architecture, last two outputs receive zero gradient
        if self.mode == "mix_tile":
            raw = raw.mean((2, 3), keepdim=True).expand_as(raw)
        return MAX_CELLS * torch.tanh(raw)

    def forward(self, x, z, q, s):
        b = x.shape[0]
        if (x.shape != (b, 3, 512, 512) or z.shape != (b, 32, 64, 64)
                or q.shape != (b, 2048, 32, 32) or s.shape != (b, 512, 64, 64)):
            raise ValueError("Expected the original RGB, FLUX, Qwen and SAM feature grids")
        local = torch.cat([F.pixel_unshuffle(F.avg_pool2d(x, 2), 4), z / 3], 1)
        vision = F.interpolate(self.dual.backbone.project(q), (64, 64),
                               mode="bilinear", align_corners=False)
        sam = self.dual.sam(s)
        context = torch.cat((local, vision, sam), 1).contiguous(memory_format=torch.channels_last)
        residual, raw = self.mix(context).split((32, 2), dim=1)
        semantic = sample_semantics(vision + sam, self.displacement(raw)) + residual
        packed = torch.cat((local, semantic), 1).contiguous(memory_format=torch.channels_last)
        return self.dual.backbone.core(packed)
