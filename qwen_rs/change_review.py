"""Restrict existing whole-mask decisions using a second prediction, never reference labels."""
import numpy as np

from .change_agreement import use_expert


POLICIES = ("clear", "shrink", "both")


def review(qwen, proposal, reviewer, pixels):
    """Return selections of the *first* proposal. A disagreement retains Qwen."""
    first = use_expert(qwen,proposal,pixels)
    second = use_expert(qwen,reviewer,pixels)
    clear,shrink = first["confirm"],first["smaller"]
    agreed_empty = clear & second["confirm"]
    agreed_smaller = shrink & second["smaller"]
    return dict(clear=agreed_empty|shrink,shrink=clear|agreed_smaller,both=agreed_empty|agreed_smaller)


def select(policy, qwen, proposal, reviewer):
    if policy not in POLICIES:
        raise ValueError("Unknown decision")
    masks = tuple(map(np.asarray,(qwen,proposal,reviewer)))
    if any(v.dtype!=np.bool_ or v.ndim!=2 or v.shape!=masks[0].shape for v in masks):
        raise ValueError("Expected three registered binary grids")
    take = review(*map(np.count_nonzero,masks),masks[0].size)[policy]
    return masks[int(take)].copy()
