"""Decode an RGB class map subject to local support from the paired semantic prediction."""
import numpy as np
from scipy.ndimage import maximum_filter

from qwen_rs.map_alignment import COLOR_RADIUS


RADIUS = 4
ARMS = ("supported","projected","strict","rotated_strict")


def restrict(semantic,generated,rotated,legend):
    """No ground truth, prompt, spatial group, or valid-area mask is available here."""
    if (semantic.ndim!=2 or semantic.size==0 or semantic.dtype!=np.uint8 or semantic.max()>10 or
            legend.shape!=(11,3) or legend.dtype!=np.uint8 or generated.shape!=(*semantic.shape,3) or
            rotated.shape!=generated.shape or generated.dtype!=np.uint8 or rotated.dtype!=np.uint8):
        raise ValueError("Expected a registered semantic prediction, two byte RGB maps and 11 colors")
    images=[v.astype(np.int32) for v in (generated,rotated)]
    def empty():
        return (np.full(semantic.shape,3*256**2,np.int32),np.zeros_like(semantic))
    raw,control,local=empty(),empty(),empty()
    allowed=np.zeros(semantic.shape,np.uint16)
    for k,swatch in enumerate(legend.astype(np.int32)):
        active=maximum_filter(semantic==k,size=2*RADIUS+1,mode="constant",cval=0)
        allowed[active]|=1<<k
        for j,(best,code) in enumerate((raw,control)):
            dist=np.square(images[j]-swatch).sum(2,dtype=np.int32)
            better=dist<best
            code[better]=k
            np.minimum(best,dist,out=best)
            if j==0:
                selected=active&(dist<local[0])
                local[0][selected]=dist[selected]
                local[1][selected]=k
    def gates(pair):
        best,code=pair
        supported=(allowed&(np.uint16(1)<<code.astype(np.uint16)))!=0
        return supported,best<=COLOR_RADIUS**2
    support,near=gates(raw)
    other,close=gates(control)
    if not np.all(local[0]<3*256**2):
        raise ValueError("No local class available")
    maps=dict(supported=np.where(support,raw[1],semantic),projected=local[1],
              strict=np.where(support&near,raw[1],semantic),
              rotated_strict=np.where(other&close,control[1],semantic))
    return maps,raw[1],control[1],support,near
