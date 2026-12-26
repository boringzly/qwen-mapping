"""Optional change review using the union of region and pixel votes."""
import numpy as np


def choices(qwen, candidate, pixels):
    """Both proposals have to be small. The second choice never adds area."""
    q, u, n = (np.asarray(x) for x in (qwen, candidate, pixels))
    if any(x.shape != n.shape or x.dtype.kind not in "iu" for x in (q, u, n)):
        raise ValueError("Expected equally shaped integer areas")
    if np.any((n <= 0) | (q < 0) | (q > n) | (u < 0) | (u > n)):
        raise ValueError("Invalid prediction size")
    matched = (q > 0) & (u > 0) & (q <= n // 100) & (u <= n // 100)
    return dict(union_agree=matched, union_trim=matched & (u < q))


def select(policy, qwen, region, pixel):
    q, r, p = (np.asarray(x) for x in (qwen, region, pixel))
    if q.ndim != 2 or any(x.dtype != bool or x.shape != q.shape for x in (q, r, p)):
        raise ValueError("Expected three co-registered binary masks")
    union = r | p
    take = choices(np.count_nonzero(q), np.count_nonzero(union), q.size)
    if policy not in take:
        raise ValueError("Unknown union policy")
    return (union if take[policy] else q).copy()
