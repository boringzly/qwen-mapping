"""Learned rejection of false change responses from the frozen RGB specialist.

The only proposals are its connected foreground pixels at the original threshold.
No mask, filename, location, group identifier or supervision enters candidate().
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


ARMS = ("raw","region","pixel","joint")
PIXEL_CAP = 128


@dataclass
class Candidate:
    pos: tuple
    ids: np.ndarray
    regions: np.ndarray
    pixels: np.ndarray

    def features(self,idx):
        return np.column_stack((self.regions[self.ids[idx]],self.pixels[idx]))


def candidate(score,frames):
    """Return eight-connected objects, symmetric image differences and score context."""
    if score.ndim!=2 or score.dtype!=np.uint8 or len(frames)!=2:
        raise ValueError("Expected one byte confidence grid and two dates")
    if any(x.dtype!=np.uint8 or x.shape!=(*score.shape,3) for x in frames):
        raise ValueError("Expected RGB images at the original resolution")
    labels,n = ndimage.label(score>=128,structure=np.ones((3,3),np.uint8))
    if not n:
        return None
    pos = np.nonzero(labels)
    ids = labels[pos]-1
    size = np.bincount(ids)
    count = len(ids)
    def mean(x):
        return np.bincount(ids,weights=x)/size
    def maximum(x):
        out = np.full(n,-np.inf)
        np.maximum.at(out,ids,x)
        return out
    def avg(x,r):
        return ndimage.uniform_filter(x,r,mode="nearest")
    def gray(x):
        return np.mean(x,axis=2,dtype=np.float32)/255
    def residual(x,y):
        low = ndimage.minimum_filter(y,3,mode="nearest")
        high = ndimage.maximum_filter(y,3,mode="nearest")
        return np.maximum(0,np.maximum(low[pos]-x[pos],x[pos]-high[pos]))
    p = score.astype(np.float32)/255
    a,b = map(gray,frames)
    rgb = np.absolute(frames[0][pos].astype(np.float32)-frames[1][pos])/255
    d = np.abs(a-b)
    da = residual(a,b)
    db = residual(b,a)
    small_a,small_b = avg(a,5),avg(b,5)
    la = np.abs(small_a[pos]-a[pos])
    lb = np.abs(small_b[pos]-b[pos])
    v = p[pos]
    pixels = np.column_stack((v,avg(p,3)[pos],avg(p,11)[pos],d[pos],avg(d,5)[pos],rgb,
        np.abs(small_a[pos]-small_b[pos]),np.minimum(da,db),np.maximum(da,db),
        np.minimum(la,lb),np.maximum(la,lb),np.minimum(a[pos],b[pos]),np.maximum(a[pos],b[pos])))
    h,w = score.shape
    bounds = ndimage.find_objects(labels,max_label=n)
    dy,dx = np.array([(y.stop-y.start,x.stop-x.start) for y,x in bounds]).T
    border = ((pos[0]==0)|(pos[1]==0)|(pos[0]==h-1)|(pos[1]==w-1))
    regions = np.column_stack((np.log1p(size),size/(dy*dx),np.minimum(dx,dy)/np.maximum(dx,dy),
        mean(border),np.full(n,count/score.size),np.full(n,np.log1p(n)),mean(v),maximum(v),
        mean(v*v)-mean(v)**2,mean(v>=.9),mean(d[pos]),mean(np.minimum(da,db)),
        mean(np.maximum(da,db)),mean(np.abs(la-lb)),mean(pixels[:,2])))
    return Candidate(pos,ids,regions.astype(np.float32),pixels.astype(np.float32))


def examples(c,y,seed):
    if y.ndim!=2 or not np.isin(y,[0,1]).all():
        raise ValueError("Expected binary training labels")
    hit = y[c.pos].astype(np.uint8)
    any_hit = np.bincount(c.ids,weights=hit)>0
    n = len(hit)
    take = min(n,PIXEL_CAP)
    idx = np.random.default_rng(seed).choice(n,size=take,replace=False)
    # Inverse probability restores the candidate pixel distribution, without label oversampling.
    return dict(region=c.regions,region_y=any_hit.astype(np.uint8),pixel=c.features(idx),
                pixel_y=hit[idx],weight=np.full(take,n/take,np.float32))


def filter_masks(score,frames,region,pixel):
    raw = score>=128
    c = candidate(score,frames)
    if c is None:
        return {k:raw.copy() for k in ARMS}
    keep = region(c.regions)[c.ids]
    component = np.zeros_like(raw)
    component[c.pos] = keep
    mask = np.zeros_like(raw)
    selected = np.empty(len(c.ids),bool)
    for i in range(0,len(selected),32768):
        idx = slice(i,i+32768)
        selected[idx] = pixel(c.features(idx))
    mask[c.pos] = selected
    return dict(raw=raw,region=component,pixel=mask,joint=component&mask)
