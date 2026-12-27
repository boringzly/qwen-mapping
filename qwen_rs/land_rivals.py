"""Train-only penalties for the strongest competing land class in homogeneous regions."""
import torch
from torch.nn import functional as F


ARMS = ("rival_pixel","rival_tile")
SCALE = .30
MIN_CELLS = 64


def interiors(h):
    """Use only complete 3x3 neighborhoods of identical 2x2 labels. Exclude the image rim."""
    if h.ndim!=4 or h.shape[1]!=11 or min(h.shape[2:])<3:
        raise ValueError("Expected 11-class histograms")
    mass,ids = h.max(1)
    # Every cell must contain four valid pixels of the same class as its neighbors.
    complete = (mass==1) & (h.sum(1)==1)
    field = F.pad(torch.where(complete,ids,-1).float(),(1,1,1,1),value=-1)
    lo = -F.max_pool2d(-field,3,1)
    hi = F.max_pool2d(field,3,1)
    keep = (lo==hi)&(lo>=0)
    return ids,keep


def weights(ids,keep):
    if ids.ndim!=3 or ids.shape!=keep.shape or keep.dtype!=torch.bool or ids.dtype!=torch.int64:
        raise ValueError("Incompatible labels or support")
    n = len(ids)
    valid = keep.float()
    count = torch.zeros(n,11,device=ids.device)
    count.scatter_add_(1,ids.flatten(1),valid.flatten(1))
    divisor = count.clamp_min(MIN_CELLS).gather(1,ids.flatten(1)).view_as(valid)
    balanced = valid/divisor
    # Normalize the whole batch, keeping tiny regions small relative to full-size regions.
    return {ARMS[0]:valid/valid.sum().clamp_min(1),
            ARMS[1]:balanced/balanced.sum().clamp_min(1/MIN_CELLS)}


def ranking(logits,ids,weight):
    if logits.shape!=(len(ids),11,*ids.shape[1:]) or weight.shape!=ids.shape:
        raise ValueError("Expected aligned land predictions")
    j = ids[:,None]
    truth = logits.gather(1,j).squeeze(1)
    competitor = logits.scatter(1,j,-torch.inf).max(1).values
    return (F.softplus(competitor-truth)*weight).sum()
