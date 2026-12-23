"""Optional validation decoders. The original predicted mask is always evaluated separately."""
from collections import Counter, defaultdict
import hashlib
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .diagnostics import boundaries, edge_counts

VERSION = "rgb7-change35-65-v1"
SEG = ("base","box","guided")
CD = ("base","low","high","trim","grow")
SIZES = ("1-16","17-64","65-256","257+")


def error_zones(mask, gold, valid):
    """Localize errors of the original mask after decoding, on the original pixel grid."""
    edge = boundaries(gold, valid)
    band = F.max_pool2d(edge.float()[None,None],5,1,2)[0,0].bool() & valid
    false, missed = mask & ~gold & valid, gold & ~mask & valid
    inside = gold & ~band & valid
    a,b,c = torch.stack(((false & band).sum(),(missed & band).sum(),inside.sum())).tolist()
    return Counter(near_fp=a, near_fn=b, interior=c)


def segment_masks(z, native):
    """Two 7x7 means, either alone or with a local regression on native RGB luma."""
    if native.shape != (1,3,*z.shape) or native.dtype != torch.uint8:
        raise ValueError("Native RGB must be on the original grid")
    r,g,b = native[0].float().unbind()
    light = (.299*r+.587*g+.114*b)/255
    score = torch.tanh(.5*z.float())
    def box(*xs):
        return F.avg_pool2d(torch.stack(xs)[None],7,1,3,count_include_pad=False)[0].unbind()
    mu,p,ii,ip = box(light,score,light.square(),light*score)
    a = (ip-mu*p)/((ii-mu.square()).clamp_min(0)+.05**2)
    slope,intercept,simple = box(a,p-a*mu,p)
    return (z>=0, simple>=0, slope*light+intercept>=0)


def change_masks(z):
    """Keep weak extensions within two pixels of a confident seed. No ground truth is used."""
    cut = math.log(.65/.35)
    base,low,high = z>=0,z.float()>=-cut,z.float()>=cut
    support = F.max_pool2d(high.float()[None,None],5,1,2)[0,0].bool()
    return (base,low,high,base & support,base | (low & support))


def variants(pred, size, native):
    task = pred["task"]
    if task not in ("segment","change") or pred["output"] is None:
        return ()
    z = F.interpolate(pred["output"],size[::-1],mode="bilinear",align_corners=False)[0,0]
    return segment_masks(z,native) if task=="segment" else change_masks(z)


def row_digest(rows):
    h = hashlib.sha256()
    for r in sorted(rows,key=lambda item:item["id"]):
        h.update(json.dumps([r[k] for k in ("id","pixels","positive","tp","fp","fn","decoders")],
                            separators=(",",":")).encode()+b"\n")
    return h.hexdigest()


def component_counts(gold, predictions, counts):
    """Count touched and half-covered reference components, never predicted instances."""
    from scipy.ndimage import label
    m = gold.cpu().numpy()
    index,n = label(m,structure=np.ones((3,3),dtype=np.uint8))
    ids = index[m]
    sizes = np.bincount(ids,minlength=n+1)[1:]
    bins = np.searchsorted([16,64,256],sizes)
    pixels = torch.from_numpy(np.flatnonzero(m)).to(predictions.device)
    selected = predictions.flatten(1).index_select(1,pixels).cpu().numpy()
    result = {}
    for name,mask,(tp,_,_) in zip(CD,selected,counts,strict=True):
        hits = np.bincount(ids[mask],minlength=n+1)[1:]
        if hits.sum()!=tp:
            raise ValueError("Component intersection drift")
        groups = result[name] = {}
        for i,key in enumerate(SIZES):
            keep = bins==i
            groups[key] = Counter(n=int(keep.sum()),hit=int((hits[keep]>0).sum()),
                                  half=int((hits[keep]*2>=sizes[keep]).sum()),
                                  tp=int(hits[keep].sum()),pixels=int(sizes[keep].sum()))
    return result


class Observer:
    def __init__(self):
        self.segments = {k:defaultdict(Counter) for k in SEG}
        self.components = {k:defaultdict(Counter) for k in CD}
        self.error = None

    def measure(self, pred, native, sample, mask, review):
        task = sample["task"]
        results = variants(pred,sample["size"],native) if pred["task"]==task else ()
        device = pred["route"].device
        target = sample["target"][0,0].to(device)
        valid,gold = target>=0,target>0
        names = SEG if task=="segment" else CD
        if not results:
            results = (torch.zeros_like(valid),)*len(names)
        masks = torch.stack(results) & valid
        if not torch.equal(masks[0],mask.to(device)):
            raise ValueError("Original decoder mismatch")
        hits = (masks & gold).sum((1,2))
        counts = torch.stack((hits,masks.sum((1,2))-hits,gold.sum()-hits),1).tolist()
        if task=="change":
            if review is None:
                raise ValueError("Change probes need per-case review")
            review["decoders"] = [row[:2] for row in counts]
            if 0<100*review["positive"]<=review["pixels"]:
                objects = component_counts(sample["target"][0,0]>0,masks,counts)
                for name,groups in objects.items():
                    for key,value in groups.items():
                        self.components[name][key].update(value)
        else:
            for name, m, (t,f,n) in zip(names,masks,counts,strict=True):
                s = self.segments[name][sample["source"]]
                s.update(n=1,tp=t,fp=f,fn=n)
                s.update(edge_counts(m,gold,valid))
                if name=="base":
                    s.update(error_zones(m,gold,valid))

    def finish(self, cases):
        if self.error:
            return dict(version=VERSION,error=self.error)
        return dict(version=VERSION,segments=self.segments,change_names=CD,components=self.components,
                    change_sha=row_digest(cases) if cases else None)
