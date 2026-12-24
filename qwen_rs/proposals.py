"""Small change proposals and local supervision on the native RGB grid."""
import torch
from torch import nn
from torch.nn import functional as F

from .joint import zero_head
from .native import block


class ChangeProposal(nn.Module):
    """Score 16x16 regions, then use soft proposals to refine individual pixels."""
    def __init__(self):
        super().__init__()
        self.regions = nn.Sequential(block(50), block(24))
        self.score = nn.Conv2d(24, 1, 1)
        self.fine = nn.Conv2d(48, 12, 1)
        self.project = nn.Conv2d(24, 8, 1)
        self.mix = block(22)
        self.delta = zero_head(24)

    def forward(self, features, difference, support, mask):
        # Each feature cell spans 2x2 original pixels. Preserve partial border cells.
        h, w = mask.shape[-2:]
        def peak(x, stride):
            return F.max_pool2d(x, stride, stride, ceil_mode=True)
        prior = peak(mask.detach().sigmoid(), 2)
        z = self.regions(torch.cat((
            F.avg_pool2d(features, 8, 8, ceil_mode=True, count_include_pad=False),
            peak(difference, 8), peak(support.sigmoid(), 2), peak(prior, 8)), 1))
        score = self.score(z)
        # Interpolate on the padded grid so an odd last row cannot shift other proposals.
        def up(x):
            return F.interpolate(x, scale_factor=8, mode="bilinear", align_corners=False)[
                ..., :features.shape[-2], :features.shape[-1]]
        gate = up(score.sigmoid())
        local = self.fine(torch.cat((features, difference), 1))
        detail = self.mix(torch.cat((local, up(self.project(z)), prior, gate), 1))
        # Bounded, signed correction. A weak proposal cannot erase the original mask.
        offset = self.delta(detail).tanh() * gate
        return mask + F.pixel_shuffle(offset, 2)[..., :h, :w], score


def proposal_loss(score, target):
    """Class-balanced focal loss, skipping partially unknown negative regions."""
    z = score.float()
    t = target.to(z.device)
    def occupied(x):
        return F.max_pool2d(x.float(), 16, 16, ceil_mode=True).bool()
    pos = occupied(t > 0)
    neg = ~pos & ~occupied(t < 0)
    if z.shape != pos.shape:
        raise ValueError("Proposal and target grids disagree")
    def focal(signed, take):
        term = F.softplus(-signed) * signed.neg().sigmoid().square()
        return (term * take).sum() / take.sum().clamp_min(1)
    return (focal(z, pos) + focal(-z, neg)) / (pos.any().float() + neg.any().float()).clamp_min(1)


def local_mask_loss(logits, target):
    """Overlapping 64px windows. Include missed positives even with no model proposal."""
    z = logits.float()
    t = target.to(z.device)
    if z.shape != t.shape:
        raise ValueError("Local mask and target grids disagree")
    def total(x):
        # Windows centered every 32 pixels, with zero contribution outside the image.
        return F.avg_pool2d(x.float(), 64, 32, padding=32, divisor_override=1)
    pos = t > 0
    n = total(pos)
    p = z.sigmoid()
    tp = total(p * pos)
    fp = total(p * (t == 0))
    # Extra positive log loss supplies gradients when probabilities are near zero.
    recall = total(F.softplus(-z) * pos) / n.clamp_min(1)
    dice = 1 - (2 * tp + 1) / (tp + fp + n + 1)
    weights = (n > 0).float() * (64 / n.clamp_min(1)).sqrt().clamp(max=1)
    return ((dice + .25 * recall) * weights).sum() / weights.sum().clamp_min(1)


def hard_negative_loss(logits, target):
    """Online mining from both empty and changed training pairs, away from annotations."""
    z = logits.float()
    t = target.to(z.device)
    if z.shape != t.shape:
        raise ValueError("Negative mining and target grids disagree")
    # Exclude windows containing foreground/unknown pixels, with a four-pixel margin.
    near = F.max_pool2d((t != 0).float(), 9, 1, 4)
    eligible = F.max_pool2d(near, 16, 16, ceil_mode=True) == 0
    peaks = F.max_pool2d(z, 16, 16, ceil_mode=True)
    # One peak per tile keeps a single large false alarm from dominating the update.
    scores = peaks.masked_fill(~eligible, -torch.inf).flatten()
    worst = scores.topk(max(1, scores.numel() // 100)).values
    valid = torch.isfinite(worst)
    return (F.softplus(worst.masked_fill(~valid, 0)) * valid).sum() / valid.sum().clamp_min(1)
