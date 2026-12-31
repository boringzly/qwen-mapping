"""Full-scene cell counts. No query selection and no background/NoData in mIoU."""
import base64
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from qwen_rs.diagnostics import edge_counts,scores
from qwen_rs.landcover import LABELS
from scripts.map_data import paint


def counts(y,pred):
    y=y.cpu().long()
    pred=pred.cpu().long()
    valid=y!=255
    if y.shape!=pred.shape or y.ndim!=2 or not valid.any() or pred.min()<0 or pred.max()>=len(LABELS):
        raise ValueError("Invalid semantic map")
    rows=[]
    for i in range(1,len(LABELS)):
        a,b=(pred==i)&valid,y==i
        e=edge_counts(a,b,valid)
        rows.append([int((a&b).sum()),int((a|b).sum()),int(b.sum()),
                     e["pred_hit"],e["pred_edges"],e["gold_hit"],e["gold_edges"]])
    return rows


def aggregate(items):
    data=np.asarray(items,dtype=np.int64)
    if data.ndim!=3 or data.shape[1:]!=(10,7) or data.min()<0:
        raise ValueError("Missing map counts")
    by_class={}
    for label,row in zip(LABELS[1:],data.sum(0).tolist(),strict=True):
        hit,union,n,ph,pe,gh,ge=row
        if hit>n or n>union or ph>pe or gh>ge:
            raise ValueError("Invalid overlap")
        edge=scores(dict(pred_hit=ph,pred_edges=pe,gold_hit=gh,gold_edges=ge))["boundary_f1"]
        by_class[label]=dict(iou=hit/max(1,union),edge=edge,support=n)
    def macro(k):
        active=[v for v in list(by_class.values())[:k] if v["support"]]
        return [sum(v[f] for v in active)/max(1,len(active)) for f in ("iou","edge")]+[len(active)]
    return dict(n=len(items),seven=macro(7),ten=macro(10),classes=by_class)


def binary_counts(y,pred):
    valid=y!=255
    a,b=(pred==1)&valid,y==1
    tp=int((a&b).sum())
    return [tp,int(a.sum())-tp,int(b.sum())-tp,int(b.sum()),int(valid.sum())]


def changes(items):
    t,f,g,p,n=np.asarray(items,dtype=np.int64).T
    small=(p>0)&(p*100<=n)
    empty=p==0
    def iou(s):
        return int(t[s].sum())/max(1,int((t+f+g)[s].sum()))
    return dict(n=len(t),cd=iou(n>0),small=iou(small),small_n=int(small.sum()),
                small_miss=int((small&(t==0)).sum()),empty_n=int(empty.sum()),
                any_empty=int((empty&(f>0)).sum()),empty_fp=int(f[empty].sum()),
                large_empty=int((empty&(100*f>=n)).sum()))


def uri(arr,photo=False):
    im=Image.fromarray(arr)
    im.thumbnail((384,384),Image.Resampling.LANCZOS if photo else Image.Resampling.NEAREST)
    buf=BytesIO()
    im.save(buf,format="JPEG" if photo else "PNG",quality=88)
    return ("data:image/jpeg;base64," if photo else "data:image/png;base64,")+base64.b64encode(buf.getvalue()).decode()


def picture(y,task):
    a=y.cpu().numpy().astype(np.uint8)
    if task=="segment":
        out=paint(a)
        out[a==255]=[125,99,155]
    else:
        out=(a==1).astype(np.uint8)*255
    return uri(out)
