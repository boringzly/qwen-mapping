"""Full-panel change replay. Compare two pixel decisions after the fixed area and island rules."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.change_consensus import MODES, reconcile
from scripts import change_regimes as regime
from scripts.map_data import ROOT, target, write
from scripts.night import checksum, parse, require


OUT = ROOT/"cd-consensus"
SRC = regime.src
REFERENCE = "f98d551d743a32e201f612a4a7ed6f6c6395f55132a20f42d019bc9e8bef1e73"
PROOF = "afd7a49febb7f8d97fe314fca62b28860c440d9d3963a628de0546eb5d54329f"


def guard():
    regime.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    guard()
    p = regime.OUT
    require(checksum(p/"verified.sha256")==PROOF and checksum(p/"audit.json")==REFERENCE and
            parse(p/"plan.json")==regime.plan() and parse(p/"audit.json")["plan"]==checksum(p/"plan.json"),
            "Unverified area rule")
    files = ("scripts/change_consensus.py","scripts/run_change_consensus.sh","qwen_rs/change_consensus.py",
             "qwen_rs/change_islands.py","scripts/change_regimes.py","scripts/change_islands.py")
    return dict(train=SRC.DIGEST,val=SRC.CD_SHA,n=SRC.N,reference=REFERENCE,proof=PROOF,
                jobs=list(SRC.JOBS),arms=list(MODES),primary="p_visual_kd restore - both_large",
                threshold=.5,small=.01,seed=42,repeats=2000,code={f:checksum(Path(f)) for f in files})


def forecasts():
    root,rows,logs,roster,selections,active,joint,match = SRC.inputs()
    ref = parse(SRC.OUT/"audit.json")
    stamp = SRC.stamp(roster)
    require(roster==parse(SRC.OUT/"private-roster.json") and stamp==parse(SRC.OUT/"prepared.json")
            and ref["prepared"]==checksum(SRC.OUT/"prepared.json"),"Changed match inputs")
    files = {}
    for j,digest in enumerate(ref["workers"]):
        path = SRC.OUT/f"worker{j}.json"
        require(checksum(path)==digest,"Changed match roster")
        files.update(parse(path))
    require(set(files)==set(roster),"Missing match predictions")
    run = np.flatnonzero(active[:,1])
    require(len(run)==ref["active"],"Unexpected active pairs")
    counts = {k:np.zeros((SRC.N,5),np.int64) for k in ("both_large",*MODES)}
    eligible = np.zeros(SRC.N,bool)
    source_digest = hashlib.sha256()
    output_digest = hashlib.sha256()

    def one(i):
        row = rows[i]
        sel,choice = active[i]
        values = SRC.ev.unpack(SRC.packed(row,i,logs),row["size"])
        masks = dict(zip(SRC.ev.MODELS,values,strict=True))
        require(sel in (1,2) and choice in (1,2),"Unknown source")
        if sel==2:
            require(files[str(i)]==checksum(SRC.OUT/f"{i}.json"),"Changed match binding")
            before = SRC.load_mask(i,row,roster,ref["prepared"])
        else:
            before = masks["joint"]
        proposal,other = ((masks["control"],masks["equal"]) if choice==1
                          else (masks["equal"],masks["control"]))
        previous = SRC.preserve(before,proposal)
        h = hashlib.sha256(np.packbits(np.stack(list(previous.values())),axis=2)).digest()
        if not regime.partition([int(before.sum())],[int(proposal.sum())],[before.size])["both_large"][0]:
            return int(i),h,None,None
        z = previous["bounded"]
        updated = reconcile(before,z,other)
        require(tuple(updated)==MODES and all(0<m.sum()<=before.sum() for m in updated.values()),
                "Invalid candidate size")
        group = dict(both_large=z,**updated)
        digest = hashlib.sha256(np.packbits(np.stack(list(group.values())),axis=2)).digest()
        # No reference annotation is read until all outputs for this pair are fixed.
        y = target(root,row)
        count = SRC.temporal.study.base.count
        require(count(before,y)==(joint if sel==1 else match)[i].tolist(),"Original prediction differs")
        return int(i),h,digest,{k:count(m,y) for k,m in group.items()}

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(run),100):
            guard()
            for i,stamp,digest,v in pool.map(one,run[start:start+100]):
                source_digest.update(i.to_bytes(4,"little")+stamp)
                if v is None:
                    continue
                eligible[i] = True
                output_digest.update(i.to_bytes(4,"little")+digest)
                for k in counts:
                    counts[k][i] = v[k]
            if start%1000==0:
                print("Verified",min(start+100,len(run)),len(run),flush=True)
    require(source_digest.hexdigest()==ref["predictions"],"Original bounded masks differ")
    return selections,eligible,counts,output_digest.hexdigest()


def score():
    controls = parse(regime.OUT/"audit.json")
    selections,valid,counts,digest = forecasts()
    rows = {}
    for job,(_,pick,original) in selections.items():
        guard()
        allowed = (pick>0)&valid
        masks = {k:np.where(allowed[:,None],v,original) for k,v in counts.items()}
        low = masks["both_large"]
        old = controls["rows"][job]
        ref = old["pieces"]["both_large"]
        require(int(allowed.sum())==ref["eligible"] and SRC.trial.change(original)==old["baseline"]
                and all(ref[k]==v for k,v in regime.effects(original,low).items()),"Different comparison")
        modes = {}
        for k in MODES:
            z = masks[k]
            require(np.array_equal(z[:,3:],original[:,3:]) and (SRC.areas(z)<=SRC.areas(original)).all()
                    and np.array_equal(SRC.areas(z)>0,SRC.areas(original)>0), "Invalid support")
            old_effect = regime.effects(original,z)
            modes[k] = dict(**old_effect,vs_bounded=SRC.trial.paired_change(low,z),
                            matched=SRC.parent.vision.controls.localization(low,z))
        rows[job] = dict(baseline=old["baseline"],control=ref["change"],eligible=ref["eligible"],
                         modes=modes,det=old["det"],weights=old["weights"])
    return dict(predictions=digest,segment=controls["segment"],rows=rows)


def main(action):
    require(__debug__ and action in ("prepare","score","check") and not torch.cuda.is_available(),"CPU only")
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        path,audit = OUT/"plan.json",OUT/"audit.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Wrong consensus plan")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        result = dict(plan=checksum(path),**cfg,**score())
        if action=="score" and not audit.exists():
            write(audit,result)
        require(parse(audit)==result and plan()==cfg,"Different replay")
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
