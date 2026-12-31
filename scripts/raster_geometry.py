"""Map production diagnostics, measured on native pixels before palette rendering."""
import numpy as np
import torch
from torch.nn import functional as F

from qwen_rs.diagnostics import boundaries
from scripts.night import require


def skeleton(mask):
    """Zhang-Suen thinning for a binary road layer."""
    m=np.pad(mask.cpu().numpy().astype(np.uint8),1)
    mid=m[1:-1,1:-1]
    while True:
        n=0
        for pass_two in (False,True):
            nb=(m[:-2,1:-1],m[:-2,2:],m[1:-1,2:],m[2:,2:],m[2:,1:-1],
                m[2:,:-2],m[1:-1,:-2],m[:-2,:-2])
            a,b,c,d=nb[::2]
            p,q=(a*c*d,a*b*d) if pass_two else (a*b*c,b*c*d)
            trans=sum((1-u)*v for u,v in zip(nb,nb[1:]+nb[:1]))
            num=sum(nb)
            remove=(mid==1)&(num>=2)&(num<=6)&(trans==1)&(p==0)&(q==0)
            n+=int(remove.sum())
            mid[remove]=0
        if not n:
            return torch.from_numpy(mid.copy()).bool()


def edge_bands(pred,truth,valid):
    a,b=boundaries(pred,valid),boundaries(truth,valid)
    edges=torch.stack((a,b))[None].float()
    out=[]
    for d in (1,2):
        pa,pb=F.max_pool2d(edges,2*d+1,1,d)[0].bool()
        out.append([int((a&pb).sum()),int(a.sum()),int((b&pa).sum()),int(b.sum())])
    return out


def geometry(y,p,land):
    y,p=y.cpu(),p.cpu()
    valid=y!=255
    out=dict(all=edge_bands(p,y,valid))
    if land:
        out["built"]=edge_bands(p==5,y==5,valid)
        out["road"]=edge_bands(p==6,y==6,valid)
        a,b=(p==6)&valid,(y==6)&valid
        u,v=skeleton(a),skeleton(b)
        out["center"]=[[int((u&b).sum()),int(u.sum()),int((v&a).sum()),int(v.sum())]]
    return out


def summarize(items):
    def score(values):
        ph,p,gh,g=map(int,values)
        require(0<=ph<=p and 0<=gh<=g,"Broken contour counts")
        precision=ph/max(1,p)
        recall=gh/max(1,g)
        return 2*precision*recall/(precision+recall) if precision+recall else 0.
    return {k:[score(v) for v in np.asarray([r[k] for r in items],dtype=np.int64).sum(0)]
            for k in items[0]}
