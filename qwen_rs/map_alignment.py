"""Per-image registration and palette checks for generated categorical maps.

Only predictions and the public legend enter this module. The two image regions
used to propose and accept a shift are disjoint, including a buffer at the seams.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


RADIUS = 16
MIN_MASS = 128
MIN_GAIN = .02
MIN_MATCH = .20
COLOR_RADIUS = 48
MIN_SUPPORT = 256
NUM_CLASSES = 11


def translate(a,shift):
    """Translate in whole pixels without wrapping or filling in any unseen class."""
    h,w = a.shape[:2]
    dy,dx = shift
    if not (-h<dy<h and -w<dx<w):
        raise ValueError("Out of range translation")
    ys = slice(max(0,dy),min(h,h+dy))
    xs = slice(max(0,dx),min(w,w+dx))
    out = a.copy()
    out[ys,xs] = a[ys.start-dy:ys.stop-dy,xs.start-dx:xs.stop-dx]
    valid = np.zeros((h,w),bool)
    valid[ys,xs] = True
    return out,valid


def outline(code):
    horizontal = code[:,1:]!=code[:,:-1]
    vertical = code[1:]!=code[:-1]
    v = np.zeros_like(code,bool)
    v[:,1:] |= horizontal
    v[:,:-1] |= horizontal
    v[1:] |= vertical
    v[:-1] |= vertical
    return ndi.gaussian_filter(v.astype(np.float32),1.,radius=3)


def surface(a,b,mask):
    # Compare exactly the same reference pixels at every lag. FFT computes the
    # sums of products; moving-map energy must also be evaluated at each lag.
    fixed = a*mask
    energy = np.square(fixed).sum()
    if energy<MIN_MASS:
        return None
    h,w = mask.shape
    def cross(x,y):
        raw = fftconvolve(x,y[::-1,::-1],mode="full")
        return raw[h-1-RADIUS:h+RADIUS,w-1-RADIUS:w+RADIUS]
    mass = cross(mask.astype(np.float32),b*b)
    dot = cross(fixed,b)
    return np.where(mass>=MIN_MASS,dot/np.sqrt(energy*np.maximum(mass,1)),0.)


def register(ref,code):
    if ref.ndim!=2 or ref.shape!=code.shape or min(ref.shape)<128:
        raise ValueError("Expected two matched label grids")
    a,b = outline(ref),outline(code)
    h,w = ref.shape
    y,x = np.ogrid[:h,:w]
    margin = RADIUS+5
    core = ((y>=margin)&(y<h-margin)&(abs(y-h//2)>=margin)&
            (x>=margin)&(x<w-margin)&(abs(x-w//2)>=margin))
    propose = (y<h//2)==(x<w//2)
    first = surface(a,b,core&propose)
    if first is None:
        return (0,0)
    row,col = np.unravel_index(first.argmax(),first.shape)
    if first[row,col]<MIN_MATCH or first[row,col]-first[RADIUS,RADIUS]<MIN_GAIN:
        return (0,0)
    second = surface(a,b,core&~propose)
    if (second is None or second[row,col]<MIN_MATCH or
            second[row,col]-second[RADIUS,RADIUS]<MIN_GAIN):
        return (0,0)
    return (int(row)-RADIUS,int(col)-RADIUS)


def nearest(rgb,palette):
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or palette.shape!=(NUM_CLASSES,3):
        raise ValueError("Expected byte image and 11 colors")
    best = np.full(rgb.shape[:2],3*256**2,np.int32)
    label = np.zeros(rgb.shape[:2],np.uint8)
    x = rgb.astype(np.int32)
    for k,c in enumerate(palette):
        dist = np.square(x-c).sum(2,dtype=np.int32)
        label[dist<best] = k
        np.minimum(best,dist,out=best)
    return label,best<=COLOR_RADIUS**2


def anchors(edge,joint,valid):
    # Avoid sampling a mixture of colors directly on the requested boundaries.
    agree = edge==joint
    constant = ndi.minimum_filter(edge,9)==ndi.maximum_filter(edge,9)
    return ndi.minimum_filter(agree&valid,9,mode="constant",cval=0)&constant


def palette_correction(rgb,palette,ref,mask):
    """Allow a small shift of each observed swatch relative to its official RGB."""
    code,_ = nearest(rgb,palette)
    observed = palette.copy()
    for k in range(NUM_CLASSES):
        selected = mask & (ref==k) & (code==k)
        if selected.sum()<MIN_SUPPORT:
            continue
        median = np.rint(np.median(rgb[selected],axis=0))
        if np.square(median-palette[k]).sum()<=COLOR_RADIUS**2:
            observed[k] = median
    return observed


def swaps(code,ref,mask):
    """Accept only reciprocal, high-purity exchanges of two non-background codes."""
    matches = np.bincount(NUM_CLASSES*code[mask].astype(int)+ref[mask],
                          minlength=NUM_CLASSES**2).reshape(NUM_CLASSES,NUM_CLASSES)
    dest = matches.argmax(1)
    remap = np.arange(NUM_CLASSES,dtype=np.uint8)
    def dominant(i,j):
        n = matches[i,j]
        return n>=MIN_SUPPORT and 5*n>=4*max(matches[i].sum(),matches[:,j].sum())
    for i,j in enumerate(dest):
        if 0<i<j and dest[j]==i and dominant(i,j) and dominant(j,i):
            remap[i],remap[j] = j,i
    return remap


def variants(edge,joint,local,rgb,palette):
    if not all(k.shape==rgb.shape[:2] and k.dtype==np.uint8 and k.max()<NUM_CLASSES for k in (edge,joint,local)):
        raise ValueError("Expected native aligned predictions")
    if not np.all((local==edge)|(local==joint)):
        raise ValueError("Invalid local alternatives")
    code,close = nearest(rgb,palette)
    shift = register(edge,code)
    aligned,valid = translate(rgb,shift)
    moved,_ = translate(code,shift)
    reliable,_ = translate(close,shift)
    mask = anchors(edge,joint,valid)
    palette2 = palette_correction(aligned,palette,edge,mask)
    recolor,ok = nearest(aligned,palette2)
    remap = swaps(recolor,edge,mask&ok)
    recolor[~valid] = moved[~valid]
    semantic = remap[recolor]
    semantic[~valid] = moved[~valid]
    def choose(evidence,near):
        return np.where(valid&near&(evidence==local),local,edge)
    # Same-class evidence is rotated along with its confidence for the spatial control.
    shifted = choose(moved,reliable)
    guarded = choose(semantic,ok&reliable)
    reverse = choose(semantic[::-1,::-1],(ok&reliable&valid)[::-1,::-1])
    maps = dict(registered=moved,recolor=recolor,semantic=semantic,shift_guard=shifted,
                corrected=guarded,rotated=reverse)
    meta = dict(shift=list(shift),anchors=int(mask.sum()),outside=int((~valid).sum()),
                swatches=int(np.any(palette2!=palette,axis=1).sum()),swaps=int((remap!=np.arange(NUM_CLASSES)).sum()//2),
                recolored=int((recolor!=moved).sum()),relabeled=int((recolor!=semantic).sum()),
                close=int((ok&valid).sum()),overlap=int(valid.sum()))
    return maps,meta
