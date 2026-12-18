"""Evaluate centerlines directly, not the two edges of a thickened line."""
from collections import Counter
import json
import torch
import torch.nn.functional as F

from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.land_experiment import VAL
from scripts.night import atomic, checksum, parse, require
from scripts.weekend import ROOT, POOL


def line_counts(pred, target, radius):
    valid=target>=0
    gold=target>0
    pred=pred.bool() & valid
    near_gold,near_pred=F.max_pool2d(torch.stack([gold,pred]).float()[None],2*radius+1,1,radius)[0].bool()
    return Counter(p=int(pred.sum()),g=int(gold.sum()),p_hit=int((pred&near_gold).sum()),
                   g_hit=int((gold&near_pred).sum()))


def score(c):
    p=c["p_hit"]/max(1,c["p"])
    r=c["g_hit"]/max(1,c["g"])
    return dict(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,length_ratio=c["p"]/max(1,c["g"]))


def measure(name):
    dest=ROOT/name
    path=POOL/"lines"
    dataset=Instructions(path,"val",768,True)
    require(len(dataset)==118 and all(r["dataset"]=="parcel-boundary" for r,*_ in dataset.items),"Wrong holdout")
    net,cfg=open_checkpoint(dest/"final",torch.device("cuda"))
    counts={r:Counter() for r in (0,1,2)}
    def collect(sample,pred):
        target=sample["target"][0,0]
        for radius,c in counts.items():
            c.update(line_counts(pred,target,radius))
    report=evaluate(net,dataset,torch.device("cuda"),.3,segment_observer=collect)
    m=report["metrics"]["segment/default"]
    require(m["n"]==118 and m["empty"]==9 and counts[0]["g"]==415071 and counts[0]["p_hit"]==m["tp"],
            "Different parcel pixels")
    result=dict(manifest=checksum(path/VAL),sha256=parse(dest/"checked.json")["sha256"],n=m["n"],routed=m["routed"],
                exact_iou=m["foreground_iou"],lines={k:score(c) for k,c in counts.items()})
    atomic(dest/"boundary.json",json.dumps(result))
    print(name,result,flush=True)
