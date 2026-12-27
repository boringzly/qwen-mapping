"""Whole-mask comparisons for two frozen temporal decoders. No target input."""
import numpy as np

from qwen_rs.temporal_selection import decisions

MODES = ("fusion", "compact", "review")


def choices(q, joint, match, pixels):
    """Return 0 for Qwen, 1 for joint, 2 for match. Expert ties favor joint."""
    q,j,m,n = map(np.asarray,(q,joint,match,pixels))
    first = decisions(q,j,n)["both_open"]
    second = decisions(q,m,n)["both_open"]
    large = q > n//100
    use_match = large & (m < j)
    base = first.astype(np.uint8)
    compact = np.where(use_match,2,base)
    preserve = np.where(first & second,np.where(m>j,2,1),0)
    return dict(fusion=base, compact=compact, review=np.where(large,compact,preserve))


def select(mode,q,joint,match):
    masks = tuple(map(np.asarray,(q,joint,match)))
    if mode not in MODES or any(x.dtype != bool or x.ndim!=2 or x.shape!=masks[0].shape for x in masks):
        raise ValueError("Expected registered mode and three same-sized binary masks")
    branch = int(choices(*(int(x.sum()) for x in masks),masks[0].size)[mode])
    return masks[branch].copy(),branch
