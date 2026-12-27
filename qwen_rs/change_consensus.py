"""Ask the second frozen area expert about pixels lost by the first. No annotations."""
import numpy as np


MODES = ("restore","vote")


def reconcile(original,bounded,other):
    """Only process eligible pairs from the no-growth, both-large rule."""
    if any(not isinstance(m,np.ndarray) or m.dtype!=np.bool_ or m.ndim!=2 or not m.size or
           m.shape!=original.shape for m in (original,bounded,other)):
        raise ValueError("Expected three native binary predictions on one grid")
    budget = np.count_nonzero(original)
    if not original.size//100 < np.count_nonzero(bounded) <= budget:
        raise ValueError("Expected an eligible large, no-larger candidate")
    # A previous area fallback is final. In that case all outputs equal the original.
    saved = original & other
    restored = bounded | saved
    voted = (bounded & (original | other)) | saved

    def cap(m):
        return m if 0 < np.count_nonzero(m) <= budget else original

    return dict(restore=cap(restored),vote=cap(voted))
