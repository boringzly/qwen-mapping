"""Filter connected changes with two paired frozen predictions. No annotation inputs."""
import numpy as np
from scipy import ndimage

VARIANTS = ("intersection","linked","regional","keep_small")


def proposals(control,equal):
    """Separate requiring a supporting pixel from trimming the outline of large regions."""
    if any(not isinstance(x,np.ndarray) or x.dtype!=np.bool_ or x.ndim!=2 or not x.size
           for x in (control,equal)) or control.shape!=equal.shape:
        raise ValueError("Expected a pair of equal-sized, non-empty binary grids")
    labels,n = ndimage.label(control,structure=np.ones((3,3),dtype=bool))
    sizes = np.bincount(labels.ravel(),minlength=n+1)
    shared = control & equal
    supported = np.bincount(labels[shared],minlength=n+1)>0
    small = sizes <= control.size//100
    small[0] = False
    linked = supported[labels]
    regional = (supported & small)[labels] | shared
    keep = small[labels] | shared
    return dict(intersection=shared,linked=linked,regional=regional,keep_small=keep)


def gate(q_area,pixels):
    """Limit substitutions to original Qwen predictions above 1% of the native grid."""
    q,p = np.asarray(q_area),np.asarray(pixels)
    if q.dtype.kind not in "iu" or p.dtype.kind not in "iu" or q.shape!=p.shape or (
            (p<=0)|(q<0)|(q>p)).any():
        raise ValueError("Unaligned predicted area and image size")
    return q>p//100
