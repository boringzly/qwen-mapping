"""FLUX.2 maps and external-expert inference on the exact 200 satellite prompts of the SAM panel."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image

from qwen_rs.diagnostics import scores
from qwen_rs.experts import consensus, land_query
from qwen_rs.landcover import LABELS
from scripts.map_data import ROOT, SAT, DATA, DIGEST, key, training, validation, target, write, save_png, paint
from scripts.map_flux import REVISION, FluxMaps, colors, reference
from scripts.sam31 import Sam31, WEIGHT
from scripts.sam_prior import PANEL, WEIGHT as QWEN, stream, load, prior_path
from scripts.sam31_panel import ROOT as SAM
from scripts.sam_panel import evaluate, url, ratio
from scripts.night import parse, require, checksum

OUT=ROOT/"flux"
ORDER=[j*20+k for k in range(20) for j in range(10)]
MODES=("base","sam","plain","example","joint")
PARTS=2


def protocol():
    ref,_=reference()
    return dict(sha=DIGEST,sam=WEIGHT,flux=REVISION,panel=PANEL,parent=QWEN,example=ref,parts=PARTS,
                code={f:checksum(Path(f)) for f in ("scripts/map_data.py","scripts/map_flux.py",
                      "scripts/map_panel.py","qwen_rs/experts.py","scripts/sam31.py")})


def infer(i,s,r,sam,flux,example):
    z,route=load(i,s)
    im=s["native"][0].permute(1,2,0).contiguous().numpy()
    require(route=="segment" and z.shape==(512,512),"4B route or grid changed")
    label=land_query(s["prompt"])
    variants,_=sam.infer(z,[im],s["prompt"])
    masks={"base":z>=0,"sam":variants["edge"]}
    raw={}
    maps={}
    coverage={}
    for method,ref in (("plain",None),("example",example)):
        image=flux.generate(im,ref)
        code,valid=colors(image)
        masks[method]=code==label
        maps[method]=code
        coverage[method]=float(valid.mean())
        raw[method]=image
    masks["joint"],stats=consensus(z,masks["sam"],code,valid,label)
    # Only now load the full ground truth for scoring.
    y=target(SAT,r)
    require(label==r["foreground"] and np.array_equal(y==label,s["target"][0,0].numpy()>0)
            and np.array_equal(y!=255,s["target"][0,0].numpy()>=0),"Different target")
    counts=evaluate(masks,s["target"][0,0],True)
    prior=parse(SAM/"cases"/f"{i}.counts.json")
    require(prior["prior"]==checksum(prior_path(i)) and counts["base"]==prior["metrics"]["base"],
            "Different Qwen prediction")
    dense={}
    for method,code in maps.items():
        ok=y!=255
        dense[method]=np.bincount(y[ok].astype(int)*11+code[ok],minlength=121).reshape(11,11).tolist()
    if i%20==0:
        write(OUT/f"gallery{i}.json",dict(prompt=s["prompt"],image=url(im),label=url(paint(y)),valid=url(y!=255),
            raw={k:url(v) for k,v in raw.items()},maps={k:url(paint(v)) for k,v in maps.items()},
            masks={k:url(v & (y!=255)) for k,v in masks.items()},truth=url(y==label)))
    return dict(index=i,label=label,tile=key(r),counts=counts,coverage=coverage,stats=stats,dense=dense)


def summary(ids):
    cases=[parse(OUT/f"{i}.counts.json") for i in ids]
    require([r["index"] for r in cases]==ids and Counter(r["label"] for r in cases)==dict.fromkeys(
            range(1,11),len(ids)//10),"Incomplete or altered comparison")
    results={}
    for method in MODES:
        cls=[]
        for j in range(1,11):
            c=sum((Counter(r["counts"][method]) for r in cases if r["label"]==j),Counter())
            cls.append((ratio(c),scores(c)["boundary_f1"]))
        results[method]=dict(seven=np.mean(cls[:7],axis=0).tolist(),ten=np.mean(cls,axis=0).tolist(),
                             classes=dict(zip(LABELS[1:],cls)))
    unique={r["tile"]:r for r in cases}
    for m in ("plain","example"):
        mat=np.sum([c["dense"][m] for c in unique.values()],axis=0)
        ious=np.diag(mat)/np.maximum(mat.sum(0)+mat.sum(1)-np.diag(mat),1)
        results[m].update(dense=float(ious[1:].mean()),
                          coverage=float(np.mean([c["coverage"][m] for c in unique.values()])))
    gallery=OUT/"gallery.json"
    write(gallery,[parse(OUT/f"gallery{i}.json") for i in range(0,200,20)])
    result=dict(n=len(cases),unique=len(unique),rows=results,protocol=protocol(),gallery=checksum(gallery),
                accepted=sum(r["stats"]["accepted"] for r in cases),flips=sum(r["stats"]["flips"] for r in cases))
    write(OUT/("summary.json" if len(ids)==200 else "pilot.json"),result)


def run(part):
    rows=training("land")
    _,val=validation("land",rows)
    lookup={r["id"]:r for r in val}
    if part=="prepare":
        require(not OUT.exists() and parse(SAM/"summary.json")["protocol"]["sam31"]==WEIGHT,"Check SAM")
        OUT.mkdir(parents=True)
        write(OUT/"plan.json",protocol())
        return
    require(parse(OUT/"plan.json")==protocol(),"Changed map protocol")
    if part=="publish":
        import time
        for n in (20,200):
            while not all((OUT/f"{i}.counts.json").exists() for i in ORDER[:n]):
                time.sleep(15)
            if n==200:
                for j in range(PARTS):
                    while not (OUT/f"worker{j}.json").exists():
                        time.sleep(10)
                    require(parse(OUT/f"worker{j}.json")=={str(i):checksum(OUT/f"{i}.counts.json")
                        for i in ORDER[j::PARTS]},"Map shard mismatch")
            summary(ORDER[:n])
            print("Verified",n,flush=True)
        return
    j=int(part)
    require(j in range(PARTS) and not (OUT/f"worker{j}.json").exists(),"Finished or invalid shard")
    sam=Sam31()
    flux=FluxMaps()
    ref,example=reference()
    require(ref==parse(OUT/"plan.json")["example"],"Changed reference")
    samples={}
    for i,s in stream():
        if i>=200:
            break
        if i in ORDER[j::PARTS]:
            samples[i]=s
    finished={}
    for i in ORDER[j::PARTS]:
        s=samples[i]
        r=lookup[s["id"]]
        path=OUT/f"{i}.counts.json"
        if not path.exists():
            write(path,infer(i,s,r,sam,flux,example))
        require(parse(path)["index"]==i and parse(path)["tile"]==key(r),"Map mismatch")
        finished[str(i)]=checksum(path)
        print("checked",j,len(finished),flush=True)
    write(OUT/f"worker{j}.json",finished)


if __name__=="__main__":
    run(sys.argv[1])
