"""Native-grid metrics for geometry, with scoreable line segments before polygonization."""
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage

from qwen_rs.carto_loss import axis
from qwen_rs.diagnostics import boundaries
from scripts.raster_geometry import edge_bands,skeleton

LINK=np.ones((3,3),np.uint8)


def draw_segments(segments,shape):
    result=torch.zeros(shape,dtype=torch.bool)
    if len(segments):
        ends=segments[:,:4].cpu().view(-1,2,2)
        xy=torch.lerp(ends[:,0,None],ends[:,1,None],torch.linspace(0,1,20)[None,:,None]).long()
        result[xy[...,1],xy[...,0]]=True
    return result


def gap_count(mid,road):
    """Missed centreline components of >=4 pixels touching two disconnected visible runs."""
    missed,n=ndimage.label(mid&~road,LINK)
    visible,_=ndimage.label(mid&road,LINK)
    if not n:
        return 0
    labels=np.bincount(missed.ravel())
    count=0
    for i,box in enumerate(ndimage.find_objects(missed),1):
        if labels[i]<4:
            continue
        window=tuple(slice(max(0,d.start-1),d.stop+1) for d in box)
        neighbors=ndimage.binary_dilation(missed[window]==i,LINK)
        ids=visible[window][neighbors]
        count+=int(np.unique(ids[ids>0]).size>=2)
    return count


def line_match(a,b,r):
    p,q=F.max_pool2d(torch.stack((a,b))[None].float(),r*2+1,1,r)[0].bool()
    return [int((a&q).sum()),int(a.sum()),int((b&p).sum()),int(b.sum())]


def regularity(a,b):
    """Fraction of annotated boundary pixels close to a prediction with matching tangent."""
    p,q=axis(torch.stack((a,b))[:,None].float())
    aligned=(p*q).sum(0)>=.8660254  # cos(2 * 15 degrees)
    return aligned


def target_info(y,kind):
    valid=y!=255
    b=y==1
    edge=boundaries(b,valid)
    line=skeleton(b) if kind in ("road","land") else edge
    return valid,b,edge,line


def measure(pred,info,kind,segments=None):
    valid,b,edge,mid=info
    a=pred.cpu().bool()&valid
    item=Counter(n=1,tp=int((a&b).sum()),fp=int((a&~b).sum()),fn=int((b&~a).sum()),
                 empty=int(not b.any()),false=int(not b.any() and a.any()),
                 blank_px=int(a.sum()) if not b.any() else 0,
                 small=int(0<int(b.sum())<=int(valid.sum())/100),
                 missed=int(0<int(b.sum())<=int(valid.sum())/100 and not (a&b).any()))
    def add(name,values):
        for i,n in enumerate(values):
            item[name+str(i)]=n
    for radius,v in enumerate(edge_bands(a,b,valid),1):
        add("boundary"+str(radius),v)
    if kind in ("road","land"):
        thin=skeleton(a)
        add("cl",[int((thin&b).sum()),int(thin.sum()),int((mid&a).sum()),int(mid.sum())])
        item["gaps"]=gap_count(mid.numpy(),a.numpy())
    if kind=="building":
        near=F.max_pool2d(boundaries(a,valid)[None,None].float(),5,1,2)[0,0].bool()
        item["parallel"]=int((edge&near&regularity(a,b)).sum())
        item["walls"]=int(edge.sum())
    if segments is not None:
        item["lines"]=len(segments)
        line=draw_segments(segments,b.shape)&valid
        add("line",line_match(line,mid,2))
    return dict(item)


def score(rows):
    total=Counter()
    for r in rows:
        total.update(r)
    def ratio(a,b):
        return a/b if b else None
    def f(name):
        a,b,c,d=[total[name+str(i)] for i in range(4)]
        return (2*a*c/(a*d+b*c) if a*d+b*c else 0.) if d else None
    return dict(n=total["n"],iou=ratio(total["tp"],total["tp"]+total["fp"]+total["fn"]),
                edge1=f("boundary1"),edge2=f("boundary2"),center=f("cl"),
                gaps=total["gaps"],angle=ratio(total["parallel"],total["walls"]),
                small=total["small"],missed=total["missed"],empty=total["empty"],
                false=total["false"],blank_px=total["blank_px"],line=f("line"),lines=total["lines"])
