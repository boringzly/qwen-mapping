"""Where did confirmed 4B changes lose or gain all overlap? Post-hoc evaluation only."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from qwen_rs.change_geometry import measure
from qwen_rs.change_presence import select
from qwen_rs.temporal_review import choices
from scripts import change_presence as parent, temporal_audit as temporal
from scripts.change_expert import count
from scripts.decision_gallery import errors
from scripts.map_data import ROOT, CD_SHA, DIGEST, key, rgb, target, training, validation, write
from scripts.night import checksum, parse, require
from scripts.sam_panel import url
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"cd-geometry"
JOB = "p_visual_kd"
REFERENCE = "e76a297766e0f5abbb793308b66bad0100dcf1498b82ed78e24a67fd089edafc"
PARENT = "e3106c61464472002ec095d2360890490e83ac186bf6e000a4082988572159e8"
trial,ev = parent.trial,parent.ref.ev
GROUPS = ("blank","partial","separate")
BUCKETS = ("blank","1-2","3-8","9-32","33+")


def guard():
    parent.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    require(parent.plan()==parse(parent.OUT/"plan.json") and checksum(parent.OUT/"plan.json")==PARENT
            and checksum(parent.OUT/"audit.json")==REFERENCE
            and parse(parent.OUT/"checked.json")==dict(plan=PARENT,sha=REFERENCE), "Unverified decisions")
    files = ("scripts/change_geometry.py","qwen_rs/change_geometry.py","scripts/run_change_geometry.sh",
             "scripts/temporal_eval.py","scripts/temporal_train.py","scripts/decision_gallery.py",
             "scripts/sam_panel.py","scripts/map_data.py")
    return dict(parent=PARENT,reference=REFERENCE,train=DIGEST,val=CD_SHA,job=JOB,n=22248,small=3964,
                arms=["compact","confirm"],groups=list(GROUPS),bins=list(BUCKETS),distance="chessboard",
                connectivity=8,threshold=.5,code={p:checksum(Path(p)) for p in files})


def cohort(train):
    root,rows=validation("change",train)
    require(rows==temporal.panel() and len(rows)==22248 and not set(map(key,train)).intersection(map(key,rows)),
            "Validation mismatch")
    old = parse(parent.OUT/"audit.json")["rows"][JOB]
    baseline = trial.OUT/(JOB+".json")
    require(checksum(baseline)==parent.previous.SOURCES[JOB],"Changed checkpoint")
    src = parse(baseline)["rows"][JOB]
    path = trial.map_joint.ROOT/JOB
    require(old["weights"]==src["weights"]==checksum(path/"final/rs.safetensors")
            and checksum(path/"change/review.jsonl")==src["records"],"Changed Qwen predictions")
    raw = counts_by_id(path)
    q = np.array([raw[r["id"]] for r in rows],np.int64)
    frozen = temporal.read_pairs(rows,{k:temporal.SOURCE[k] for k in ("inference","validation")})
    j,m = frozen["joint"],frozen["match"]
    base,_ = parent.vision.route(q,j,m)
    branch = choices(*(v[:,:2].sum(1) for v in (q,j,m)),q[:,4])["compact"]
    maps,shards = ev.counts(root,rows,parent.ref.FROZEN)
    require(shards==parent.ref.parent_report()["shards"] and np.array_equal(maps["joint"],j)
            and trial.change(q)==src["change"] and trial.change(base)==old["baseline"],"Control mismatch")
    arrays = (base,maps["control"],maps["equal"])
    policy = select(*(v[:,:2].sum(1) for v in (q,*arrays)),q[:,4])
    data = np.stack(arrays,1)
    picks = {}
    for name,indices in policy.items():
        z = data[np.arange(len(rows)),indices]
        require(trial.change(z)==old["modes"][name]["change"] and
                parent.transitions(base,z)==old["modes"][name]["transitions"],"Changed transition counts")
        picks[name] = z
    small = (q[:,3]>0)&(q[:,3]*100<=q[:,4])
    affected = small&((base[:,0]>0)!=(picks["confirm"][:,0]>0))
    require(small.sum()==3964 and int(affected.sum())==48 and (branch[affected]>0).all() and
            (policy["confirm"][affected]>0).all(),"Unexpected transition cohort")
    for k in ("stable","shrink"):
        require(not (small&~affected&((base[:,0]>0)!=(picks[k][:,0]>0))).any(),
                "Other transition outside confirm set")
    for i in np.flatnonzero(affected):
        guard()
        arm = ("qwen","joint","match")[int(branch[i])]
        new = ("compact","control","equal")[int(policy["confirm"][i])]
        mode = "lost" if base[i,0]>0 else "gained"
        retained = {k:bool(policy[k][i]) for k in ("confirm","stable","shrink")}
        yield root,int(i),rows[i],arm,new,base[i],picks["confirm"][i],mode,retained


def bucket(d):
    return BUCKETS[0 if d is None else 1+int(d>2)+int(d>8)+int(d>32)]


def analyze(dest,check):
    train = training("change")
    report,index,examples = {},{},{}
    nets=encoders=None
    for root,i,row,arm,new,b,z,mode,retained in cohort(train):
        tile = key(row)
        file = ev.OUT/f"pair-{i:05}.npy"
        require(parse(file.with_suffix(".json"))==dict(config=parent.ref.FROZEN,i=i,key=tile,sha=checksum(file)),
                "Changed prediction")
        maps = dict(zip(ev.MODELS,ev.unpack(np.load(file,allow_pickle=False),row["size"]),strict=True))
        frames = rgb(root,row)
        if arm=="match":
            path = OUT/f"match-{i}.npy"
            if not path.exists():
                require(not check and not (OUT/"private-index.json").exists(),"Missing sealed match prediction")
                if nets is None:
                    nets,digest = temporal.study.frozen(train)
                    require(digest==temporal.SOURCE["inference"],"Wrong match model")
                    encoders = temporal.study.base.cache.aligned.encoder(),temporal.study.vision.visual.encoder()
                replay = temporal.ev.predict(nets,encoders,frames)
                require(np.array_equal(replay["joint"],maps["joint"]),"Different reference mask")
                with path.with_suffix(".tmp").open("wb") as f:
                    np.save(f,replay["match"],allow_pickle=False)
                path.with_suffix(".tmp").replace(path)
            maps[arm]=np.load(path,allow_pickle=False)
        left,right=maps[arm],maps[new]
        y=target(root,row).astype(bool)
        require(count(left,y)==b.tolist() and count(right,y)==z.tolist(),"Different masks")
        hit,miss=(left,right) if mode=="lost" else (right,left)
        stat = measure(hit,miss,y)
        group,gap = stat["group"],bucket(stat["gap"])
        index[str(i)] = dict(key=tile,source=arm,expert=new,outcome=mode,used=retained,
                             match=checksum(path) if arm=="match" else None,**stat)
        for k,switched in retained.items():
            t = report.setdefault(k,{s:Counter() for s in ("lost","gained")})[mode]
            if switched:
                t.update(["n",group,"gap_"+gap,"from_"+arm,"to_"+new])
                t.update(hit_pixels=int((hit&y).sum()),truth_pixels=int(y.sum()))
        example = mode+"_"+group
        if example not in examples:
            examples[example]=dict(prompt=row["instruction"],before=url(frames[0]),after=url(frames[1]),
                                   truth=url(y),original=errors(left,y),candidate=errors(right,y),
                                   source=arm,expert=new,gap=stat["gap"],old=b.tolist(),new=z.tolist())
        if not check and (len(index)==1 or len(index)%4==0):
            write(OUT/"status.json",dict(n=len(index),total=48,plan=checksum(OUT/"plan.json")))
            print("Geometry",len(index),48,flush=True)
    prior = parse(parent.OUT/"audit.json")["rows"][JOB]
    for k,groups in report.items():
        trans = prior["modes"][k]["vs_base"]["transition"]
        for mode,t in groups.items():
            field="loss" if mode=="lost" else "gain"
            require(t["n"]==trans[field][0]==sum(t["gap_"+x] for x in BUCKETS)==sum(t[x] for x in GROUPS)
                    and t["n"]==t["from_joint"]+t["from_match"]==t["to_control"]+t["to_equal"],
                    "Incomplete geometric accounting")
            for label in (*GROUPS,*["gap_"+x for x in BUCKETS],"from_joint","from_match","to_control","to_equal"):
                t.setdefault(label,0)
    require(len(index)==48 and len(examples)==sum(t[g]>0 for t in report["confirm"].values() for g in GROUPS),
            "Incomplete gallery")
    write(dest/"private-index.json",index)
    write(dest/"private-gallery.json",examples)
    write(dest/"audit.json",dict(plan=checksum(OUT/"plan.json"),**plan(),rows=report,
                                 index=checksum(dest/"private-index.json"),gallery=checksum(dest/"private-gallery.json"),
                                 examples=sorted(examples)))


def main(task):
    require(__debug__ and not torch.cuda.is_available() and task in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(8)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,path = plan(),OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Different plan")
        print("Plan",checksum(path),flush=True)
        if task=="score" and not (OUT/"audit.json").exists():
            analyze(OUT,False)
        if task=="check":
            with TemporaryDirectory() as tmp:
                analyze(Path(tmp),True)
                for name in ("audit.json","private-gallery.json","private-index.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name),"Replay diverged")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
