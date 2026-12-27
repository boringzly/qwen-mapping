"""Choose a whole, nonempty change prediction. Never inspect ground truth or sample IDs."""
import numpy as np
from qwen_rs.temporal_review import choices

MODES = ("compact", "keep", "agree", "smaller", "joint_check")


def decisions(qwen, joint, match, pixels):
    """Keep auto-compact's clear and large branches, vary only small nonempty substitutions."""
    q, j, m, n = map(np.asarray, (qwen, joint, match, pixels))
    baseline = choices(q, j, m, n)["compact"]
    eligible = (q <= n//100) & (j > 0) & (j < q)
    agrees = (m > 0) & (m < q)
    smaller = np.where((m > 0) & (m < j), 2, 1)
    alternatives = (0, agrees.astype(np.uint8), smaller, np.where(agrees, smaller, 0))
    return {"compact":baseline, **{k:np.where(eligible, v, baseline).astype(np.uint8)
            for k,v in zip(MODES[1:], alternatives, strict=True)}}


def select(mode, qwen, joint, match):
    masks = tuple(map(np.asarray, (qwen, joint, match)))
    if mode not in MODES or any(x.shape != masks[0].shape or x.ndim != 2 or x.dtype != bool
                                or not x.size for x in masks):
        raise ValueError("Expected a named mode and three equal binary grids")
    i = int(decisions(*(np.count_nonzero(x) for x in masks), masks[0].size)[mode])
    return masks[i].copy(), i
