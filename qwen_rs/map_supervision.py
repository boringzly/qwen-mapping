"""Opt-in training-only SAM boundary and dense specialist supervision."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

SOURCES={"land":"land-cover-v2","change":"cd","teacher":"land-cover-v2"}
CHOICES={"land":("land",),"change":("change",),"sam":("teacher",),"both":("land","change"),
         "all":("land","change","teacher")}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def tile(row):
    return hashlib.sha256(json.dumps(row["images"],ensure_ascii=False).encode()).hexdigest()


class MapSupervision:
    def __init__(self,root,mode,train,weight):
        if not 0<weight<=2:
            raise ValueError("Invalid teacher weight")
        self.root=Path(root)
        self.index={}
        self.meta=dict(mode=mode,train=train,weight=weight,artifacts={})
        for name in CHOICES[mode]:
            folder=self.root/name
            info=folder/("checked.json" if name=="teacher" else "export.json")
            manifest=json.loads(info.read_text())
            source=manifest["plan"]["dataset"] if name=="teacher" else manifest["train"]
            if source!=train or digest(folder/"index.json")!=manifest["sha"]:
                raise ValueError("Supervision differs from frozen training split")
            self.index[name]=json.loads((folder/"index.json").read_text())
            expected={"teacher":4096,"land":9100,"change":13200}[name]
            if len(self.index[name])!=expected:
                raise ValueError("Incomplete supervision")
            self.meta["artifacts"][name]=digest(info)

    def attach(self,sample,rows):
        r=rows[0]
        if any(x["split"]!="train" or x["images"]!=r["images"] for x in rows):
            raise ValueError("Expected aligned training-only targets")
        for name,index in self.index.items():
            if r.get("dataset")!=SOURCES[name]:
                continue
            k=tile(r)
            if name=="teacher":
                if k not in index:
                    continue
                p=self.root/name/(k+".png")
                if digest(p)!=index[k]["sha"]:
                    raise ValueError("Altered SAM support")
                a=np.array(Image.open(p))
                if a.shape!=tuple(r["size"][::-1]) or not np.isin(a,[0,1]).all():
                    raise ValueError("Invalid boundary support")
                sample["sam_agree"]=torch.from_numpy(a)[None,None]
            else:
                p=self.root/name/"soft"/(k+".npy")
                if digest(p)!=index[k]:
                    raise ValueError("Altered expert probabilities")
                a=np.load(p,allow_pickle=False)
                if a.dtype!=np.uint8 or a.shape!=(11 if name=="land" else 1,*r["size"][::-1]):
                    raise ValueError("Unexpected expert map")
                classes=[x["foreground"] for x in rows] if name=="land" else [0]
                sample["expert_prob"]=torch.from_numpy(a[classes])[:,None]


def teacher_loss(pred,sample):
    outputs=[pred["output"]]
    targets=[sample["target"]]
    if "paired" in pred:
        outputs.append(pred["paired"]["output"])
        targets.append(sample["paired_target"])
    y=torch.cat(targets).to(outputs[0].device)
    z=F.interpolate(torch.cat(outputs).float(),y.shape[-2:],mode="bilinear",align_corners=False)
    valid=y>=0
    fg=(y>0).float()
    def mean(v,mask):
        return (v*mask).sum()/mask.sum().clamp_min(1)
    loss=z.new_zeros(())
    if "sam_agree" in sample:
        edge=F.max_pool2d(fg,5,1,2)>-F.max_pool2d(-fg,5,1,2)
        selected=valid & edge & sample["sam_agree"].to(z.device).bool()
        loss=loss+mean(F.binary_cross_entropy_with_logits(z,fg,reduction="none"),selected)
    if "expert_prob" in sample:
        p=sample["expert_prob"].to(z.device).float()/255
        # Keep hard human labels everywhere. Match soft confidence only where the teacher agrees.
        accept=valid & torch.where(fg>0,p>=.55,p<=.45)
        kl=F.binary_cross_entropy_with_logits(z,p,reduction="none")+torch.xlogy(p,p)+torch.xlogy(1-p,1-p)
        pos=accept&(fg>0)
        neg=accept&(fg==0)
        loss=loss+(mean(kl,pos)+mean(kl,neg))/(pos.any().float()+neg.any().float()).clamp_min(1)
    return loss*len(outputs)
