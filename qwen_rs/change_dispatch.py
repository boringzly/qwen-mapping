"""Choose an entire binary mask using only predicted foreground sizes."""
import numpy as np

POLICIES = ("raw_agree", "joint_agree", "rescue", "combined", "veto")
QWEN, RAW, JOINT = 0, 1, 2


def choose(qwen, raw, joint, pixels):
    """Return a source index per pair and policy. 1% is inclusive."""
    q, r, j, n = [np.asarray(x) for x in (qwen, raw, joint, pixels)]
    if any(a.dtype.kind not in "iu" or a.shape != n.shape for a in (q, r, j, n)):
        raise ValueError("Expected equally shaped integer sizes")
    if (np.any(n <= 0) or np.any(q < 0) or np.any(q > n) or np.any(j < 0)
            or np.any(j > r) or np.any(r > n)):
        raise ValueError("Invalid foreground counts or joint mask is not a subset")
    def small(x):
        return (x > 0) & (x <= n // 100)
    matched = small(q) & small(r)
    rescue = (q == 0) & small(j)
    return dict(raw_agree=np.where(matched, RAW, QWEN),
                joint_agree=np.where(small(q) & small(j), JOINT, QWEN),
                rescue=np.where(rescue, JOINT, QWEN),
                combined=np.where(matched, RAW, np.where(rescue, JOINT, QWEN)),
                veto=np.where(small(q) & (j == 0), JOINT, QWEN))


def dispatch(policy, qwen, raw, joint):
    """Apply the same rule directly to co-registered boolean masks."""
    masks = tuple(np.asarray(m) for m in (qwen, raw, joint))
    if (policy not in POLICIES or masks[0].ndim != 2 or
            any(m.dtype != np.bool_ or m.shape != masks[0].shape for m in masks) or
            np.any(masks[2] & ~masks[1])):
        raise ValueError("Invalid policy, grid or subset")
    selected = choose(*map(np.count_nonzero, masks), masks[0].size)
    return masks[int(selected[policy])].copy()
