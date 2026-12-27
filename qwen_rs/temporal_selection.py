"""Select one whole prediction using only foreground pixel counts on the native grid."""
import numpy as np

from qwen_rs.change_agreement import use_expert


MODES = ("large_confirmed", "large_open", "both_confirmed", "both_open")


def decisions(qwen, expert, pixels):
    """Re-use the fixed 1% boundary. No ground-truth areas or IDs are accepted."""
    small = use_expert(qwen, expert, pixels)["both"]
    cutoff = np.asarray(pixels) // 100
    large = np.asarray(qwen) > cutoff
    confirmed = large & (np.asarray(expert) > cutoff)
    return dict(large_confirmed=confirmed, large_open=large,
                both_confirmed=confirmed | small, both_open=large | small)


def select(mode, qwen, expert):
    q, e = np.asarray(qwen), np.asarray(expert)
    if mode not in MODES or q.ndim != 2 or q.shape != e.shape or q.dtype != np.bool_ or e.dtype != np.bool_:
        raise ValueError("Expected two equally sized binary masks and one predefined mode")
    take = bool(decisions(np.count_nonzero(q), np.count_nonzero(e), q.size)[mode])
    return (e if take else q).copy(), take
