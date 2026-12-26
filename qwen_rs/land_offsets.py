"""Training-only boundary alignment diagnostics in (row, column) pixel coordinates."""
import numpy as np
from scipy.signal import correlate


RADIUS = 24
SUPPORT = 128
MAX_DIFF = 2
MIN_GAIN = .06


def move_labels(y, offset):
    """Translate categorical training labels. New margins have no supervision."""
    if y.shape != (512,512) or y.dtype != np.uint8:
        raise ValueError("Expected a native 512-square uint8 mask")
    dy,dx = offset
    if not all(isinstance(k,(int,np.integer)) and abs(k) <= 2*RADIUS for k in (dy,dx)):
        raise ValueError("Unexpected shift")
    def region(d):
        return slice(max(0,d),512+min(0,d))
    dst = np.full_like(y,255)
    dst[region(dy),region(dx)] = y[region(-dy),region(-dx)]
    return dst


def fields(image,y):
    """Two diagonal folds. Their search regions are disjoint even at maximum offset."""
    if (image.shape != (512,512,3) or image.dtype != np.uint8 or
        y.shape != (512,512) or y.dtype != np.uint8 or not ((y<=10)|(y==255)).all()):
        raise ValueError("Invalid training RGB or labels")
    n = np.zeros(2,np.int64)
    score = np.zeros((2,2*RADIUS+1,2*RADIUS+1),np.float64)
    x = image.astype(np.float32)
    for axis in (0,1):
        # Both edges refer to the second sample of a neighboring pair.
        v = np.roll(y,1,axis=axis)
        edge = (v!=y)&(v!=255)&(y!=255)
        d = np.minimum(50.,np.linalg.norm(x-np.roll(x,1,axis=axis),axis=-1))
        for i,r in enumerate((32,288)):
            for j,c in enumerate((32,288)):
                mark = edge[r:r+192,c:c+192]
                if not mark.any():
                    continue
                a = d[r-RADIUS:r+192+RADIUS,c-RADIUS:c+192+RADIUS].astype(np.float64)
                a = (a-a.mean())/(1.+a.std())
                score[i^j] += correlate(a,mark.astype(np.float64),mode="valid",method="fft")
                n[i^j] += int(mark.sum())
    return (score/np.maximum(1,n[:,None,None])).round(7),n


def peak(a):
    if a.shape != (2*RADIUS+1,2*RADIUS+1):
        raise ValueError("Invalid search grid")
    if a.min()==a.max():
        return (0,0)
    return tuple(int(x)-RADIUS for x in np.unravel_index(a.argmax(),a.shape))


def measure(image,y):
    grid,n = fields(image,y)
    a,b = map(peak,grid)
    pooled = peak(grid.mean(0))
    def at(k,p):
        return float(grid[k,RADIUS+p[0],RADIUS+p[1]])
    origin = [at(k,(0,0)) for k in (0,1)]
    other = [at(0,b),at(1,a)]
    reverse = [at(0,(-b[0],-b[1])),at(1,(-a[0],-a[1]))]
    eligible = bool(n.min()>=SUPPORT)
    consistent = (eligible and max(map(abs,a+b+pooled))<RADIUS and
                  all(abs(u-v)<=MAX_DIFF for t,q in ((a,b),(a,pooled),(b,pooled)) for u,v in zip(t,q)))
    accepted = consistent and min(o-z for o,z in zip(other,origin))>=MIN_GAIN
    return dict(n=n.tolist(),first=list(a),second=list(b),offset=list(pooled),eligible=eligible,
                consistent=consistent,accepted=accepted,origin=origin,other=other,reverse=reverse)
