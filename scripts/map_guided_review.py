"""Prospective check on the remaining 180 instructions in the fixed panel. No prompt or threshold search."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from scripts import map_guided as pilot
from scripts.map_data import ROOT, save_png, write
from scripts.map_flux import FluxMaps, REVISION
from scripts.map_panel import ORDER, PANEL, QWEN, load, stream, prior_path, evaluate, ratio, scores, land_query
from scripts.night import parse, checksum, require

OUT=ROOT/"guide180"
IDS=ORDER[20:]
MODES=("base","guided","restricted","boundary","smooth")


def boundary_edits(z,raw):
    """Compare edits supported by nearby generated pixels with a same-size non-generative control."""
    pred,valid=pilot.decode_binary(raw)
    q=z>=0
    accept=np.abs(z)<.75
    area=ndi.maximum_filter(q,5)&~ndi.minimum_filter(q,5)&accept
    win=np.ones((3,3),np.int16)
    def votes(mask):
        return ndi.convolve(mask.astype(np.int16),win,mode="constant",cval=0)
    support=(votes(valid&pred)>=5)&pred | (votes(valid&~pred)>=5)&~pred
    return dict(boundary=np.where(area&valid&support,pred,q),
                smooth=np.where(area,ndi.median_filter(q,size=3,mode="nearest"),q))


def summary(rows):
    require([r["index"] for r in rows]==IDS and Counter(r["label"] for r in rows)==dict.fromkeys(range(1,11),18),
            "Different panel")
    result={}
    for name in MODES:
        values=[]
        for j in range(1,11):
            c=Counter()
            for r in rows:
                if r["label"]==j:
                    c.update(r["counts"][name])
            values.append([ratio(c),scores(c)["boundary_f1"]])
        totals=Counter()
        for r in rows:
            c=r["counts"][name]
            e=r["effects"][name]
            b=r["counts"]["base"]
            require(b["fp"]+b["fn"]-c["fp"]-c["fn"]==e["corrected"]-e["damaged"],"Edit accounting mismatch")
            totals.update(e)
            totals.update(fp=c["fp"],fn=c["fn"],empty_fp=c["fp"] if not b["tp"]+b["fn"] else 0,
                          empty=int(not b["tp"]+b["fn"]),better=int(e["corrected"]>e["damaged"]),
                          worse=int(e["corrected"]<e["damaged"]))
        result[name]=dict(seven=np.mean(values[:7],axis=0).tolist(),ten=np.mean(values,axis=0).tolist(),
                          classes=values,**totals)
    return result


def run():
    pilot_result=parse(pilot.OUT/"progress.json")
    require(len(IDS)==180 and len(set(IDS+pilot.IDS))==200 and pilot_result["n"]==20
            and pilot_result["metrics"]==checksum(pilot.OUT/"metrics.json"),"Missing or overlapping pilot")
    cfg=parse(pilot.OUT/"plan.json")
    require(cfg["parent"]==QWEN and cfg["panel"]==PANEL and cfg["flux"]==REVISION and cfg["ids"]==pilot.IDS
            and all(checksum(Path(k))==v for k,v in cfg["code"].items()),"Changed prompt or baseline")
    spec=dict(implementation=checksum(Path(__file__)),pilot=checksum(pilot.OUT/"plan.json"),ids=IDS)
    manifest=OUT/"plan.json"
    if not manifest.exists():
        write(manifest,spec)
    require(parse(manifest)==spec,"Plan changed")
    result=OUT/"progress.json"
    if result.exists() and parse(result).get("rows"):
        return
    samples={}
    for i,s in stream():
        if i>=200:
            break
        samples[i]=s
    require(len(samples)==200,"Missing samples")
    earlier={hashlib.sha256(samples[i]["native"][0].contiguous().numpy().tobytes()).digest() for i in pilot.IDS}
    unique=set()
    flux=None
    state=dict(parent=QWEN,flux=REVISION,plan=checksum(manifest))
    for j,i in enumerate(IDS,1):
        require(not (OUT/"stop").exists() and not (ROOT/"stop").exists(),"Paused")
        s=samples[i]
        z,route=load(i,s)
        require(route=="segment" and z.shape==(512,512),"Different grid")
        unique.add(hashlib.sha256(s["native"][0].contiguous().numpy().tobytes()).digest())
        path=OUT/f"{i}.png"
        marker=OUT/f"{i}.json"
        if not marker.exists():
            if flux is None:
                flux=FluxMaps()
            rgb=s["native"][0].permute(1,2,0).contiguous().numpy()
            raw=pilot.refine(flux,rgb,z>=0,land_query(s["prompt"]))
            save_png(path,raw)
            write(marker,dict(sha=checksum(path),prior=checksum(prior_path(i))))
        require(parse(marker)==dict(sha=checksum(path),prior=checksum(prior_path(i))),"Changed prediction")
        write(result,dict(n=j,**state))
        print("Checked",i,j,flush=True)
    rows=[]
    for i in IDS:
        s=samples[i]
        path=OUT/f"{i}.png"
        require(checksum(path)==parse(OUT/f"{i}.json")["sha"],"Output changed before validation")
        raw=np.asarray(Image.open(path))
        z,_=load(i,s)
        extra=boundary_edits(z,raw)
        r=pilot.score(i,s,raw)
        y=s["target"][0,0]
        r["counts"].update(evaluate(extra,y,True))
        r["effects"].update({k:pilot.edits(z>=0,v,y.numpy()) for k,v in extra.items()})
        rows.append(r)
    write(OUT/"metrics.json",rows)
    write(result,dict(n=len(rows),rows=summary(rows),unique=len(unique),reused=len(unique&earlier),
                      metrics=checksum(OUT/"metrics.json"),**state))
    print("Verified",len(rows),flush=True)


if __name__=="__main__":
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
