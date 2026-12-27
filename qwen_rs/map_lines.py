"""Preserve narrow classes predicted by the frozen semantic decoder, before export."""
import numpy as np

RADIUS = 3


def supports(code):
    """Return predicted thin regions, with and without along-line consistency."""
    if not isinstance(code,np.ndarray) or code.ndim!=2 or code.dtype!=np.uint8 or min(code.shape)<7 or code.max()>10:
        raise ValueError("Expected native uint8 class IDs in [0,10]")
    h,w = code.shape
    # Exclude candidates whose opposite samples would cross the edge of the tile.
    pad = np.pad(code,RADIUS,constant_values=255)
    def shift(dy,dx):
        i,j = RADIUS+dy,RADIUS+dx
        return pad[i:i+h,j:j+w]
    narrow = np.zeros_like(code,dtype=bool)
    linked = narrow.copy()
    for dy,dx in ((0,1),(1,0)):
        a,b = shift(dy*RADIUS,dx*RADIUS),shift(-dy*RADIUS,-dx*RADIUS)
        cross = (code!=0)&(a!=255)&(b!=255)&(code!=a)&(code!=b)
        narrow |= cross
        along = np.zeros_like(narrow)
        for offset in (-1,0,1):
            y,x = dx+dy*offset,dy+dx*offset
            along |= (shift(y,x)==code)&(shift(-y,-x)==code)
        linked |= cross&along
    return narrow,linked


def preserve(semantic,source,accept):
    if source.shape!=semantic.shape or source.dtype!=np.uint8 or source.max()>10 or (
            accept.shape!=semantic.shape or accept.dtype!=np.bool_ or semantic.dtype!=np.uint8 or
            semantic.ndim!=2 or semantic.max()>10):
        raise ValueError("Incompatible class maps")
    return np.where(accept,semantic,source)
