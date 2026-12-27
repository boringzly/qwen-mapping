"""Coarse class occupancy conditioned on RGB-only features, with training-set priors."""
import torch
from torch.nn import functional as F

from qwen_rs.land_presence import Presence, corrections

GRID = 4
ARMS = ("support_tile", "support_local", "support_mean")


def targets(mask):
    """A 128-pixel region is usable when it contains any supervised pixels."""
    if (mask.ndim != 3 or mask.shape[1:] != (512, 512) or not len(mask) or mask.dtype != torch.uint8
            or ((mask > 10) & (mask != 255)).any()):
        raise ValueError("Invalid training target")
    b = len(mask)
    blocks = mask.view(b, GRID, 128, GRID, 128).transpose(2, 3).reshape(b, GRID, GRID, -1)
    valid = (blocks != 255).any(-1)
    if not valid.flatten(1).any(1).all():
        raise ValueError("No valid regions")
    hits = torch.zeros((b, GRID, GRID, 256), device=mask.device)
    hits.scatter_(-1, blocks.long(), 1.)
    return hits[..., 1:11], valid


class RegionalPresence(Presence):
    def __init__(self):
        super().__init__()
        self.register_buffer("regions", torch.tensor(0, dtype=torch.long))

    def forward(self, q, s, z):
        b = len(q)
        if (q.shape != (b, 2048, 32, 32) or s.shape != (b, 512, 64, 64)
                or z.shape != (b, 32, 64, 64)):
            raise ValueError("Incompatible visual features")
        x = torch.cat((q, F.avg_pool2d(s, 2), F.avg_pool2d(z, 2)), 1)
        h = self.project(x.contiguous(memory_format=torch.channels_last))
        features = torch.cat((F.avg_pool2d(h, 8), F.max_pool2d(h, 8)), 1)
        return self.readout(features.permute(0, 2, 3, 1))


def adjust(logits, tile_bias, regional, counts, regions):
    """All three interventions use the same unmodified native-resolution scores."""
    b = len(logits)
    if (logits.shape != (b, 11, 512, 512) or tile_bias.shape != (b, 11, 1, 1)
            or regional.shape != (b, GRID, GRID, 10) or not torch.isfinite(logits).all()
            or not torch.isfinite(tile_bias).all() or (tile_bias.abs() > 1).any()
            or (tile_bias[:, 0] != 0).any()):
        raise ValueError("Invalid native scores or class corrections")
    bias = corrections(regional.reshape(-1, 10), counts, regions)["presence_both"]
    bias = bias.reshape(b, GRID, GRID, 11).permute(0, 3, 1, 2)
    local = F.interpolate(bias, (512, 512), mode="bilinear", align_corners=False)
    return dict(zip(ARMS, (logits + tile_bias, logits + local, logits + (tile_bias + local) * .5)))
