"""Separate the effect of replacing masks in three predicted-size ranges."""
import numpy as np

from .change_components import gate


REGIMES = ("both_small", "crossing", "both_large", "proposal_small")


def partition(original, proposal, pixels):
    """Classify only proposals that have already passed the nonempty area check."""
    source, candidate, n = map(np.asarray,(original,proposal,pixels))
    before = gate(source,n)
    after = gate(candidate,n)
    if source.ndim != 1 or not source.size or (candidate == 0).any() or (candidate > source).any():
        raise ValueError("Expected nonempty proposals no larger than the dispatched masks")
    return dict(both_small=~before, crossing=before & ~after, both_large=after, proposal_small=~after)
