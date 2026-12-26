"""Whole-mask dispatch constrained by the existing empty-scene reporting bands."""
import numpy as np


POLICIES = ("raw_band", "vote_band", "tiny_raw")


def band(area, pixels):
    """For nonempty predictions, split at >=0.1% and >=1%, using exact integer arithmetic."""
    return (area > (pixels - 1)//1000).astype(np.int8) + (area > (pixels - 1)//100)


def sources(qwen, raw, union, pixels):
    """Return indices into [Qwen, raw expert, union]. Inputs are only prediction sizes."""
    q, r, u, n = (np.asarray(x) for x in (qwen, raw, union, pixels))
    if any(x.shape != n.shape or x.dtype.kind not in "iu" for x in (q, r, u, n)):
        raise ValueError("Expected equally shaped integer areas")
    if np.any((n <= 0) | (q < 0) | (q > n) | (u < 0) | (u > r) | (r > n)):
        raise ValueError("Invalid sizes or union is outside the raw mask")
    active = (q > 0) & (q <= n//100)
    qb, rb, ub = (band(x, n) for x in (q, r, u))
    same_raw = active & (r > 0) & (r <= n//100) & (rb == qb)
    same_union = active & (u > 0) & (u <= n//100) & (ub == qb)
    tiny = active & (r > 0) & (rb == 0)
    return dict(raw_band=np.where(same_raw, 1, 0), vote_band=np.where(same_union, 2, 0),
                tiny_raw=np.where(tiny, 1, np.where(same_union, 2, 0)))


def select(policy, qwen, raw, union):
    masks = tuple(np.asarray(x) for x in (qwen, raw, union))
    q, r, u = masks
    if q.ndim != 2 or any(x.dtype != bool or x.shape != q.shape for x in masks) or np.any(u & ~r):
        raise ValueError("Expected aligned binary masks and union within raw")
    if policy not in POLICIES:
        raise ValueError("Unknown routing policy")
    index = sources(q.sum(), r.sum(), u.sum(), q.size)[policy]
    return masks[int(index)].copy()
