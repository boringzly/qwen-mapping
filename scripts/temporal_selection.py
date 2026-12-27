"""Paired replay of fixed large-mask routing on the complete frozen temporal study."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.temporal_selection import decisions, MODES
from scripts import temporal_audit as base
from scripts.map_data import CD_SHA, DIGEST, ROOT, write
from scripts.night import checksum, parse, require


OUT = ROOT / "temporal-selection"
PARENT = "2be46377c3a3f197b09cbccf843342ebcf26caadeba366e85232b6eacf80d077"
LOCK = "769de0c8ac6f8659b1adf34323762758fec6cbb27f2c80339bfd97b4bf55aaf6"
EXPERTS = ("joint", "match")


def guard():
    base.guard()
    require(not (OUT/"stop").exists() and not (ROOT.parent/"transfer-v1"/"stop").exists(), "Paused")


def plan():
    path = base.OUT/"verified.sha256"
    require(checksum(path)==LOCK and checksum(base.OUT/"scores.json")==PARENT and
            parse(base.OUT/"plan.json")==base.plan(), "Different temporal source")
    for line in path.read_text().splitlines():
        sha,name = line.split("  ")
        require(checksum(base.OUT/name)==sha, "Source changed")
    return dict(parent=PARENT,train=DIGEST,val=CD_SHA,n=22248,threshold=.5,small=.01,
                jobs=list(base.JOBS),experts=list(EXPERTS),modes=list(MODES),
                primary="joint/large_confirmed",seed=42,repeats=2000,
                code={p:checksum(Path(p)) for p in ("scripts/temporal_selection.py",
                    "qwen_rs/temporal_selection.py","scripts/transfer_audit.py",
                    "qwen_rs/change_agreement.py","scripts/run_temporal_selection.sh")})


def replay(q, v, masks, control):
    require(q.shape==v.shape==(22248,5) and np.array_equal(v[:,3:],q[:,3:]), "Mismatched references")
    # TP + FP is exactly the total number of predicted positive pixels.
    area, extra, pixels = q[:,0]+q[:,1], v[:,0]+v[:,1], q[:,4]
    routes = decisions(area,extra,pixels)
    old,count = base.prior.route(q,v)
    require(tuple(routes)==MODES and count==control["n_expert"] and
            base.summarize(old,masks)==control["change"], "Small-mask control drift")
    results = {}
    for name,take in routes.items():
        guard()
        routed = np.where(take[:,None],v,q)
        small = area<=pixels//100
        require(not take[area==0].any() and
                np.array_equal(routed[small],(old if name.startswith("both_") else q)[small]),
                "Changed small-mask rule")
        replaced = int(take.sum())
        large = int((take & ~small).sum())
        require(replaced==large+(count if name.startswith("both_") else 0), "Route counts overlap")
        results[name] = dict(n_expert=replaced,n_large=large,
                             cleared=int((take & (extra==0)).sum()),change=base.summarize(routed,masks),
                             vs_qwen=base.trial.paired_change(q,routed),
                             vs_control=base.trial.paired_change(old,routed))
    return results


def score():
    rows = base.panel()
    data = base.read_pairs(rows,{k:base.SOURCE[k] for k in ("inference","validation")})
    _,masks,jobs = base.controls(rows)
    prior = parse(base.OUT/"scores.json")
    require(tuple(jobs)==base.JOBS and prior["n"]==22248 and prior["val"]==CD_SHA, "Different cohort")
    for k in EXPERTS:
        require(all(prior["rows"][k][f]==x for f,x in base.summarize(data[k],masks).items()),
                "Standalone score changed")
    results = {}
    for job,(q,_) in jobs.items():
        ref = prior["routing"][job]
        require(base.trial.change(q)==ref["original"], "Reference changed")
        results[job] = {k:replay(q,data[k],masks,ref["experts"][k]) for k in EXPERTS}
        print("Compared",job,flush=True)
    return dict(plan=checksum(OUT/"plan.json"),source=PARENT,train=DIGEST,val=CD_SHA,n=len(rows),rows=results)


def main(action):
    require(__debug__ and action in ("prepare","score","check") and not torch.cuda.is_available(),
            "Use the offline CPU image")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        cfg,path = plan(),OUT/"plan.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg, "Different plan")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        result = score()
        guard()
        path = OUT/"audit.json"
        require(plan()==cfg,"Source changed")
        if action=="score" and not path.exists():
            write(path,result)
        require(result==parse(path),"Replay mismatch")
        print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
