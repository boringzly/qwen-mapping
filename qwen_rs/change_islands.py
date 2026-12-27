"""Guard small disconnected components of the current mask before a whole-mask replacement."""
import numpy as np
from scipy import ndimage

MODES = ("shrink", "detached", "bounded", "small", "small_bounded")


def preserve(original, candidate):
    """Inputs are the actual old dispatch and a nonempty, no-larger expert proposal."""
    if any(not isinstance(m,np.ndarray) or m.dtype!=np.bool_ or m.ndim!=2 or not m.size
           for m in (original,candidate)) or original.shape!=candidate.shape:
        raise ValueError("Expected matching binary maps")
    budget = np.count_nonzero(original)
    if not 0 < np.count_nonzero(candidate) <= budget:
        raise ValueError("Apply the nonempty shrink gate first")
    labels,n = ndimage.label(original,structure=np.ones((3,3),bool))
    sizes = np.bincount(labels.ravel(),minlength=n+1)
    touched = np.bincount(labels[candidate],minlength=n+1)>0
    small = sizes <= original.size//100
    small[0] = False
    disjoint = candidate | (small & ~touched)[labels]
    all_small = candidate | small[labels]

    def cap(mask):
        # Do not rank components or trim pixels to fit. Keep the old map intact on overflow.
        return original if np.count_nonzero(mask)>budget else mask

    return dict(shrink=candidate,detached=disjoint,bounded=cap(disjoint),
                small=all_small,small_bounded=cap(all_small))
