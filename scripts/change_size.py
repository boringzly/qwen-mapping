"""Compare predicted-area policies using locked change masks and fixed Qwen checkpoints."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import TEMPORAL, decide
from qwen_rs.change_size import MODES, choices
from scripts import change_components as ref, vision_routes as vision
from scripts.map_data import ROOT, CD_SHA, DIGEST, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"cd-size"
trial = vision.trial
ANCHOR = "19005c85262558fa590a6e71865531f4c2d2d7d5dae5993d7f6375fe511e7a07"
COMPONENTS = "6fbb0d77ecc0470950dba125043cf144f157f429925fc6dacad3516d25f653b3"
VISION_KD = "fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59"
SOURCES = dict(**ref.SOURCES,p_visual_kd="b7937b42e863777cc0ebed2a7acaf0a56d50665529b1a83861055e015a660894")


def guard():
    ref.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    kd = vision.OUT/"visual_kd"
    require(ref.plan()==parse(ref.OUT/"plan.json") and
            checksum(ref.OUT/"verified.sha256")=="534284ce4c9e0f332c34f9269b9c6df132a4254d6fc32189d2ca386ec3d829b8" and
            checksum(ref.OUT/"audit.json")==COMPONENTS and
            checksum(ref.ev.OUT/"audit.json")==ANCHOR and
            checksum(ref.ev.OUT/"verified.sha256")=="af0e4f9b6061e489b8ef2c41f0679e964254474cb5ee2708f7356e960e8624b3" and
            parse(ref.OUT/"audit.json")["parent"]==ANCHOR and
            parse(kd/"plan.json")==vision.plan("visual_kd") and
            checksum(kd/"audit.json")==VISION_KD and
            parse(kd/"checked.json")==dict(plan=checksum(kd/"plan.json"),sha=VISION_KD) and
            all(checksum(trial.OUT/(k+".json"))==v for k,v in SOURCES.items()),"Different references")
    files = ("scripts/change_size.py","qwen_rs/change_size.py","scripts/change_components.py",
             "scripts/temporal_balance_eval.py","scripts/transfer_controls.py","scripts/transfer_audit.py",
             "scripts/vision_routes.py","qwen_rs/change_components.py","scripts/scale_change_audit.py")
    return dict(train=DIGEST,val=CD_SHA,models=SOURCES,anchor=ANCHOR,parent=COMPONENTS,kd=VISION_KD,
                modes=list(MODES),primary="p_visual_kd switch - compact",area=.01,threshold=.5,
                seed=42,repeats=2000,n=22248,code={p:checksum(Path(p)) for p in files})


def compare(q,base,maps):
    guard()
    control,equal = maps["control"],maps["equal"]
    require(all(np.array_equal(x[:,3:],q[:,3:]) for x in (control,equal,base)),"Different truth grid")
    sizes = [x[:,:2].sum(1) for x in (q,control,equal)]
    decisions = choices(*sizes,q[:,4])
    data = np.stack([base,control,equal],1)
    picked = {}
    keep = sizes[0]<=q[:,4]//100
    for k,idx in decisions.items():
        z = data[np.arange(len(q)),idx]
        require(np.array_equal(z[keep],base[keep]) and (idx[keep]==0).all(),"Changed small Qwen cases")
        picked[k] = z
    stats = {}
    for k,z in picked.items():
        guard()
        stats[k] = dict(change=trial.change(z),vs_base=trial.paired_change(base,z),
                        vs_control=trial.paired_change(picked["control"],z),
                        localization=vision.controls.localization(base,z),
                        routes=np.bincount(decisions[k],minlength=3).tolist())
    return stats


def score():
    parent = ref.parent_report()
    record = parse(ref.OUT/"audit.json")
    high = parse(vision.OUT/"visual_kd"/"audit.json")
    require(record["segment"]==high["segment"],"Different land dispatch")
    rows = ref.study.audit.panel()
    root,val = validation("change",training("change"))
    require(len(rows)==22248 and rows==val and all(
        decide("change",r["instruction"],[r["size"][::-1]]*len(r["images"]))[0]==TEMPORAL for r in rows),
        "Changed dispatch")
    stored = ref.study.audit.read_pairs(rows,{k:ref.study.audit.SOURCE[k] for k in ("inference","validation")})
    maps,shards = ref.ev.counts(root,rows,ref.FROZEN)
    require(shards==parent["shards"] and np.array_equal(maps["joint"],stored["joint"]) and
            all(trial.change(x)==parent["rows"][k]["change"] for k,x in maps.items()),"Different inputs")
    result = {}
    for job in SOURCES:
        guard()
        obj = trial.verify(job)
        require(obj==parse(trial.OUT/(job+".json")),"Changed source")
        src = obj["rows"][job]
        raw = counts_by_id(trial.map_joint.ROOT/job)
        q = np.array([raw[r["id"]] for r in rows],np.int64)
        base,uses = vision.route(q,stored["joint"],stored["match"])
        expected = record["rows"].get(job) or high["rows"][job]
        require(src["detector"]["n"]==2784 and src["detector"]["f1"]==expected["det"] and
                all(src[k]["routed"]==1000 for k in trial.VIEWS) and
                src["weights"]==expected["weights"] and trial.change(q)==src["change"] and
                trial.change(base)==expected.get("baseline",expected.get("change")) and
                uses==expected["routes"],"Mismatched Qwen panel")
        stats = compare(q,base,maps)
        if job in record["rows"]:
            for k in ("control","equal"):
                old = expected["modes"][k]
                require(old["change"]==stats[k]["change"] and old["localization"]==stats[k]["localization"]
                        and old["vs_control"]==stats[k]["vs_base"],"Modified intervention")
        result[job] = dict(weights=src["weights"],det=src["detector"]["f1"],baseline=trial.change(base),
                           modes=stats)
    return dict(rows=result,segment=high["segment"])


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = plan()
        path,audit = OUT/"plan.json",OUT/"audit.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed protocol")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = dict(plan=checksum(path),**cfg,**score())
        if action=="score" and not audit.exists():
            write(audit,report)
        require(parse(audit)==report and plan()==cfg,"Replay mismatch")
        if action=="check":
            write(OUT/"checked.json",dict(plan=checksum(path),sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
