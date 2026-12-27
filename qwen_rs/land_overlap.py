"""Training-only, class-balanced overlap on the native supervision grid."""
import torch
from torch.nn import functional as F

from qwen_rs.land_contrast import loss as native_loss
from qwen_rs.land_lines import HALO


ARMS = ("iou_flat", "iou_far")
RADIUS = 8
SCALE = .30


def neighborhood(labels):
    """Per-class square dilation, including the real halo at internal crop edges."""
    if (labels.ndim != 3 or labels.dtype != torch.uint8 or min(labels.shape) < 1 or
            ((labels > 10) & (labels != 255)).any()):
        raise ValueError("Expected native land codes")
    ids = torch.arange(1, 8, device=labels.device)[None, :, None, None]
    present = labels[:, None] == ids
    width = 2 * RADIUS + 1
    # Two sliding sums compute the exact 17x17 union without a large unfold.
    for axis in (-2, -1):
        x = present.transpose(axis, -1)
        padded = F.pad(x, (RADIUS + 1, RADIUS), value=False)
        integral = padded.cumsum(-1, dtype=torch.int32)
        present = (integral[..., width:] > integral[..., :-width]).transpose(axis, -1)
    return present


def supervision(y, nearby):
    """Keep each class's total valid negative weight fixed, including empty tiles."""
    if (y.ndim != 3 or y.dtype != torch.uint8 or nearby.dtype != torch.bool
            or nearby.shape != (len(y), 7, *y.shape[1:]) or RADIUS > HALO
            or ((y > 10) & (y != 255)).any()):
        raise ValueError("Unaligned land grid")
    ids = torch.arange(1, 8, device=y.device)[None, :, None, None]
    pos = y[:, None] == ids
    if (pos & ~nearby).any():
        raise ValueError("Missing positive support")
    negative = (y[:, None] != 255) & ~pos
    distant = negative & ~nearby
    reduce = (0, 2, 3)
    count = negative.sum(reduce, keepdim=True)
    weight = negative.float() + distant.float()
    weight *= count / weight.sum(reduce, keepdim=True).clamp_min(1.)
    return pos, negative, weight


def overlap(scores, pos, negatives):
    """Average over foreground classes represented in this batch, leaving CE active for all."""
    if scores.shape != (len(pos), 11, *pos.shape[2:]) or pos.shape != negatives.shape or pos.size(1) != 7:
        raise ValueError("Wrong score grid")
    p = scores.softmax(1)[:, 1:8]
    reduce = (0, 2, 3)
    gold = pos.sum(reduce)
    matched = (p * pos).sum(reduce)
    union = gold + (p * negatives).sum(reduce)
    live = gold > 0
    return ((1. - matched / union.clamp_min(1.)) * live).sum() / live.sum().clamp_min(1)


def loss(arm, scores, y, regions, masks):
    if arm not in ARMS:
        raise ValueError("Unknown overlap study")
    extra = overlap(scores, masks[0], masks[1 if arm == ARMS[0] else 2])
    return native_loss("line_pair", scores, y, regions) + SCALE * extra
