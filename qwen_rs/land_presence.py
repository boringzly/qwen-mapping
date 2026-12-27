"""Image-level evidence for ten land classes, shared by three fixed corrections."""
import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("presence_down", "presence_up", "presence_both")


def present(mask):
    """Count each class once per training tile. Other and ignored pixels are not classes."""
    if mask.ndim != 3 or mask.dtype != torch.uint8 or ((mask > 10) & (mask != 255)).any():
        raise ValueError("Bad training codes")
    if not (mask != 255).flatten(1).any(1).all():
        raise ValueError("No valid labels")
    hits = torch.zeros((len(mask), 256), device=mask.device)
    hits.scatter_(1, mask.flatten(1).long(), 1.)
    return hits[:, 1:11]


def corrections(logits, counts, n):
    """Zero correction at the training prior. No class may move by more than one logit."""
    if (logits.ndim != 2 or logits.shape[1] != 10 or counts.shape != (10,)
            or not torch.isfinite(logits).all() or n <= 0 or not ((counts > 0) & (counts < n)).all()):
        raise ValueError("Invalid presence scores or training frequencies")
    d = torch.tanh((logits - torch.logit(counts.float() / n)) * .5)
    d = F.pad(d, (1, 0))[:, :, None, None]
    return dict(zip(ARMS, (d.clamp_max(0.), d.clamp_min(0.), d)))


class Presence(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.BatchNorm2d(2048 + 512 + 32, affine=False),
            nn.Conv2d(2048 + 512 + 32, 64, 1, bias=False),
            nn.BatchNorm2d(64), nn.SiLU(),
        )
        self.readout = nn.Linear(128, 10)
        self.register_buffer("counts", torch.zeros(10, dtype=torch.long))

    def forward(self, q, s, z):
        b = len(q)
        if (q.shape != (b, 2048, 32, 32) or s.shape != (b, 512, 64, 64)
                or z.shape != (b, 32, 64, 64)):
            raise ValueError("Unmatched Qwen, SAM or FLUX grid")
        x = torch.cat((q, F.avg_pool2d(s, 2), F.avg_pool2d(z, 2)), 1)
        h = self.project(x.contiguous(memory_format=torch.channels_last)).flatten(2)
        return self.readout(torch.cat((h.mean(2), h.amax(2)), 1))
