"""Paired effect of the 4B vision LR with fixed SAM, FLUX.2 and temporal expert routing."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from qwen_rs.auto_experts import TEMPORAL, decide
from qwen_rs.temporal_review import choices
from scripts import auto_compact_audit as compact, transfer_audit as trial, transfer_controls as controls
from scripts.map_data import ROOT, DIGEST, CD_SHA, SAT_SHA, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id

OUT = ROOT/"vision-routes"
REF = "0ef0bdcff0482db6461adbf85af0142f30090800f565222aab9d417777be164d"
STUDIES = {"vision":None, "visual_kd":"both", "visual_all":"all"}


def contrasts(setting):
    source = STUDIES[setting]
    pairs = {}
    for p in ("p_","q_"):
        job = p+setting
        base,mode,w,lr = trial.map_joint.JOBS[job]
        before = p+source if source else base
        if source:
            require(trial.map_joint.JOBS[before]==(base,mode,w,"1.5e-6"),"Unmatched training")
        else:
            require(mode is None and w==0,"Unexpected teacher")
            cmd = trial.scale.args(base)
            require(cmd[cmd.index("--vision-lr")+1]=="1.5e-6","Different source vision LR")
        require(lr=="5e-6","Unexpected vision LR")
        pairs[job] = before
    return pairs


def guard(folder):
    compact.review.guard()
    require(not any((d/"stop").exists() for d in (folder,OUT,compact.OUT)), "Paused")


def plan(setting):
    guard(OUT/setting)
    require(checksum(compact.OUT/"audit.json")==REF and
            parse(compact.OUT/"checked.json")==dict(sha=REF,train=DIGEST) and
            parse(compact.OUT/"audit.json")["plan"]==compact.plan(),"Changed deployment")
    pairs = contrasts(setting)
    jobs = list(pairs)+(list(pairs.values()) if STUDIES[setting] else [])
    files = ("scripts/vision_routes.py","scripts/transfer_audit.py","scripts/transfer_controls.py",
             "scripts/scale_change_audit.py","scripts/temporal_audit.py","scripts/temporal_review.py",
             "scripts/auto_compact_audit.py","scripts/extension_scores.py","scripts/night_analysis.py")
    return dict(train=DIGEST,val=CD_SHA,sat=SAT_SHA,reference=REF,pairs=pairs,policy="compact",
                sources={k:checksum(trial.OUT/(k+".json")) for k in jobs},
                code={k:checksum(Path(k)) for k in files},n=22248,seed=42,repeats=2000)


def route(q,j,m):
    require(q.shape==j.shape==m.shape and q.ndim==2 and q.shape[1]==5 and
            np.array_equal(q[:,3:],j[:,3:]) and np.array_equal(q[:,3:],m[:,3:]),"Mismatched panel")
    # Whole-mask decisions depend on three predicted areas and the image size only.
    areas = [x[:,:2].sum(1) for x in (q,j,m)]
    ids = choices(*areas,q[:,4])[compact.expert.MODE]
    selected = np.stack((q,j,m),1)[np.arange(len(q)),ids]
    expected = np.where(areas[0]>q[:,4]//100,np.minimum(areas[1],areas[2]),np.minimum(*areas[:2]))
    require(np.array_equal(expected,selected[:,:2].sum(1)),"Unexpected selection")
    return selected,np.bincount(ids,minlength=3).tolist()


def replay(folder,cfg):
    parent = parse(compact.OUT/"audit.json")
    land = compact.original.original
    temporal = compact.original.temporal
    segment,groups = land.dispatched_land()
    require(segment==parent["segment"] and segment["wordings"]==2 and
            decide("detect","",())[0]=="boxes","Changed land prompts or detection route")
    rows = temporal.panel()
    require(all(decide("change",r["instruction"],[r["size"][::-1]]*len(r["images"]))[0]
                ==TEMPORAL for r in rows),"Unsupported change prompt")
    src = temporal.read_pairs(rows,{k:temporal.SOURCE[k] for k in ("inference","validation")})
    verified = {}
    for job in cfg["sources"]:
        guard(folder)
        record = trial.verify(job)
        require(record==parse(trial.OUT/(job+".json")),"Changed source")
        verified[job] = record["rows"][job]
        base = record["base"]
        require(verified.setdefault(base,record["rows"][base])==record["rows"][base],"Unmatched base")
    result,paired = {},{}
    for high,low in cfg["pairs"].items():
        arrays = {}
        for job in (low,high):
            guard(folder)
            root = trial.map_joint.ROOT if job in cfg["sources"] else trial.scale.ROOT
            ref = verified[job]
            effects = {}
            for view in trial.VIEWS:
                rec = ref[view]
                require(rec["routed"]==rec["route"]["segment"]==rec["n"]==1000,"Need task-level routes")
                raw = parse(root/"scores"/job/(view+".json"))
                _,original,_ = trial.masks(raw,trial.LABELS["satellite"])
                effects[view] = trial.paired_masks({"qwen":original,"auto":groups},trial.FOCUS,
                        names=("qwen","auto"),contrasts=[("qwen","auto")])["auto − qwen"]
            counts = counts_by_id(root/job)
            q = np.array([counts[r["id"]] for r in rows],np.int64)
            require(trial.change(q)==ref["change"] and ref["detector"]["n"]==2784,"Wrong task records")
            z,routes = route(q,src["joint"],src["match"])
            arrays[job] = (q,z)
            result[job] = dict(weights=ref["weights"],det=ref["detector"]["f1"],routes=routes,
                               change=trial.change(z),vs_qwen=trial.paired_change(q,z),segment=effects)
            if job in parent["rows"]:
                require(all(result[job][k]==v for k,v in parent["rows"][job].items()),"Control drift")
        raw = controls.localization(arrays[low][0],arrays[high][0])
        a,b = arrays[low][1],arrays[high][1]
        effect = trial.paired_change(a,b)
        auto = controls.localization(a,b)
        for data,i in ((raw,0),(auto,1)):
            v = [trial.change(arrays[j][i])["areas"]["small"] for j in (low,high)]
            require(v[1]["half"]-v[0]["half"]==data["gained_half"]-data["lost_half"] and
                    sum(map(sum,data["matrix"]))==3964,"Wrong localization counts")
        result[high]["vs_control"] = effect
        paired[high] = dict(single=raw,compact=auto)
        print("Confirmed",low,high,flush=True)
    return dict(plan=checksum(folder/"plan.json"),segment=segment,rows=result,paired=paired,**cfg)


def main(action,setting):
    require(__debug__ and not torch.cuda.is_available(),"CPU only")
    torch.set_num_threads(2)
    folder = OUT/setting
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan(setting)
        path = folder/"plan.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Different plan")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = replay(folder,cfg)
        path = folder/"audit.json"
        if action=="score" and not path.exists():
            write(path,report)
        require(plan(setting)==cfg and parse(path)==report,"Changed results")
        if action=="check":
            write(folder/"checked.json",dict(sha=checksum(path),plan=report["plan"]))
        print(action,checksum(path),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setting",choices=STUDIES)
    cli.add_argument("action",choices=("prepare","score","check"))
    args = cli.parse_args()
    main(args.action,args.setting)
