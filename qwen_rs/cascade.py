"""Instruction-conditioned mask refinement on the original RGB grid."""
import torch
from torch import nn
from torch.nn import functional as F

from .joint import down, zero_head
from .native import block, resize
from .proposals import proposal_loss


def peak(x, factor):
    return F.max_pool2d(x, factor, factor, ceil_mode=True)


def expand(x, factor, size):
    # Pooling pads the bottom/right cell. Do not stretch a partial cell across the raster.
    return F.interpolate(x, scale_factor=factor, mode="bilinear",
                         align_corners=False)[..., :size[0], :size[1]]


def pixels(x, grid):
    return F.pixel_shuffle(x, 2)[..., :grid[0], :grid[1]]


class ChangeCascade(nn.Module):
    """Locate at stride 16, refine at stride 2 and predict four distinct subpixels."""
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(64, 12, 1)
        self.region = nn.Sequential(block(62), block(24))
        self.locate = nn.Conv2d(24, 1, 1)
        self.project = nn.Conv2d(24, 8, 1)
        self.local = nn.Conv2d(48, 16, 1)
        self.refine = block(43)
        self.delta = zero_head(24)

    def forward(self, features, difference, global_map, support, mask):
        size = features.shape[-2:]
        prior = peak(mask.detach().sigmoid(), 2)
        strength = support.sigmoid()
        coarse = peak(difference, 8)
        z = self.region(torch.cat((down(down(down(features))), coarse, peak(strength, 2),
                                   peak(prior, 8), resize(self.context(global_map), coarse.shape[-2:])), 1))
        score = self.locate(z)
        gate = expand(score.sigmoid(), 8, size)
        fine = self.local(torch.cat((features, difference), 1))
        texture = fine - F.avg_pool2d(fine, 3, 1, 1, count_include_pad=False)
        fused = self.refine(torch.cat((fine, texture, expand(self.project(z), 8, size),
                                       gate, expand(strength, 4, size), prior), 1))
        # The bypass lets a missed proposal recover, even on an isolated changed pixel.
        delta = self.delta(fused).tanh() * (.5 + 1.5 * gate)
        return mask + pixels(delta, mask.shape[-2:]), score


class ChangeVerifier(nn.Module):
    """An independent background check at stride 8, conditioned on the provisional mask."""
    def __init__(self):
        super().__init__()
        self.check = nn.Sequential(block(52), block(24))
        self.reject = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.reject.weight)
        nn.init.zeros_(self.reject.bias)

    def forward(self, features, difference, coarse, candidate):
        # A false-alarm example trains the verifier without teaching the locator to go quiet.
        p = candidate.detach().sigmoid()
        diff = peak(difference.detach(), 4)
        prior = expand(coarse.detach().sigmoid(), 2, diff.shape[-2:])
        top = peak(p, 8)
        z = self.check(torch.cat((down(down(features.detach())), diff, prior, top,
                                  F.avg_pool2d(p, 8, 8, ceil_mode=True, count_include_pad=False),
                                  F.avg_pool2d(top, 3, 1, 1, count_include_pad=False)), 1))
        reject = self.reject(z)
        # Only explicit evidence of background can subtract from a candidate.
        penalty = reject.tanh().clamp_min(0) * (1.5 - prior)
        return candidate - expand(penalty, 8, p.shape[-2:]), reject


def cascade_loss(coarse, candidate, target):
    """Train on missed positives as well as predicted regions. Soft IoU penalizes spill."""
    t = target.to(candidate.device)
    if t.shape != candidate.shape:
        raise ValueError("Candidate and target grids disagree")
    def total(x):
        return F.avg_pool2d(x.float(), 64, 32, 32, divisor_override=1)
    p = candidate.float().sigmoid()
    pos = t > 0
    n = total(pos)
    hit = total(p * pos)
    union = n + total(p * (t == 0))
    # Do not drive global logit inflation on almost empty windows.
    obj = 1 - (hit + .5) / (union + .5)
    weights = (n > 0).float() * (128 / n.clamp_min(1)).sqrt().clamp_max(1)
    return proposal_loss(coarse, t) + (weights * obj).sum() / weights.sum().clamp_min(1)


def verifier_loss(reject, candidate, target):
    """Emphasize high-scoring false candidates. Exclude uncertain borders and nodata."""
    t = target.to(reject.device)
    changed = peak((t > 0).float(), 8) > 0
    clear = peak(F.max_pool2d((t != 0).float(), 5, 1, 2), 8) == 0
    if reject.shape != changed.shape or candidate.shape != t.shape:
        raise ValueError("Verification and target grids disagree")
    hard = peak(candidate.detach().float(), 8).sigmoid()
    z = reject.float()
    def mean(value, w):
        return (value * w).sum() / w.sum().clamp_min(1)
    positive = mean(F.softplus(z), changed.float())
    negative = mean(F.softplus(-z), clear * (1 + 15 * hard.square()))
    return (positive + negative) / (changed.any().float() + clear.any().float()).clamp_min(1)


class RegionDecoder(nn.Module):
    """Use per-query foreground/background prototypes and a separate contour residual."""
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(64, 24, 1)
        self.coarse = block(72)
        self.mid = block(48)
        self.fine = block(75)
        self.edge = nn.Conv2d(24, 4, 1)
        self.area = zero_head(24)
        self.border = zero_head(24)

    @staticmethod
    def similarities(x, prior):
        # Keep each prompt independent even when the RGB stem is shared.
        x = F.normalize(x.float(), dim=1, eps=1e-5)
        def cosine(weight):
            proto = (x * weight).sum((2, 3), keepdim=True) / weight.sum((2, 3), keepdim=True).clamp_min(1)
            return (x * F.normalize(proto, dim=1, eps=1e-5)).sum(1, keepdim=True)
        return torch.cat((cosine(prior.square()), cosine((1-prior).square())), 1)

    def forward(self, features, global_map, mask):
        grid = mask.shape[-2:]
        size = features.shape[-2:]
        mid = down(features)
        low = down(mid)
        prior = down(mask.detach().float().sigmoid())
        context = resize(self.context(global_map), low.shape[-2:])
        low = self.coarse(torch.cat((low, peak(features, 4), context), 1))
        mid = self.mid(torch.cat((mid, expand(low, 2, mid.shape[-2:])), 1))
        sim = self.similarities(mid, down(prior))
        texture = features - F.avg_pool2d(features, 3, 1, 1, count_include_pad=False)
        x = self.fine(torch.cat((features, texture, expand(mid, 2, size),
                                 expand(sim, 2, size), prior), 1))
        contour = self.edge(x)
        gate = contour.sigmoid()
        delta = self.area(x) * (1 - gate) + self.border(x) * gate
        return mask + pixels(delta, grid), pixels(contour, grid)
