"""Optional inference with external experts. Inputs are RGB and predictions only."""
import numpy as np
from scipy import ndimage as ndi
from .landcover import LABELS


def land_query(prompt):
    hits=[i for i,name in enumerate(LABELS) if i and name in prompt]
    if len(hits)!=1:
        raise ValueError("Expected one supported land class in the instruction")
    return hits[0]


def consensus(z,sam,code,valid_color,label):
    """Conditional correction. Reject off-palette or inconsistent maps, preserve confident decisions."""
    if z.ndim!=2 or not (z.shape==sam.shape==code.shape==valid_color.shape) or not np.isfinite(z).all():
        raise ValueError("Unregistered expert predictions")
    if not 1<=label<len(LABELS):
        raise ValueError("Unknown class")
    q=z>=0
    f=code==label
    overlap=int((q&f).sum())/max(1,int((q|f).sum()))
    acceptable=valid_color.mean()>=.80 and overlap>=.40
    near=ndi.maximum_filter(q,5)&~ndi.minimum_filter(q,5)
    agree=(f==sam)&valid_color&near&(np.abs(z)<.75)
    out=np.where(agree,sam,q) if acceptable else q.copy()
    return out,dict(accepted=bool(acceptable),overlap=overlap,flips=int((q!=out).sum()))
