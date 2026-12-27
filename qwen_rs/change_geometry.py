"""Geometry of lost or recovered small-change hits, for evaluation only."""
import numpy as np
from scipy import ndimage


def measure(first,second,truth):
    """first touches truth, second misses it. Distances are on the native grid."""
    for m in (first,second,truth):
        if m.dtype!=np.bool_ or m.ndim!=2 or m.shape!=truth.shape or not m.size:
            raise ValueError("Need aligned binary arrays")
    if not (first&truth).any() or (second&truth).any():
        raise ValueError("Expected hit followed by miss")
    labels,_ = ndimage.label(first,structure=np.ones((3,3),bool))
    ids = np.unique(labels[first&truth])
    hit_objects = np.isin(labels,ids)
    if not second.any():
        return dict(group="blank",gap=None,shared=0,area=int(hit_objects.sum()))
    gap = int(ndimage.distance_transform_cdt(~second,metric="chessboard")[truth].min())
    overlap = int((second&hit_objects).sum())
    return dict(group="partial" if overlap else "separate",gap=gap,shared=overlap,area=int(hit_objects.sum()))
