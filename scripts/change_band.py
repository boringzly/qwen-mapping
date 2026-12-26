"""Exploratory replay of fixed size-based policies on the original full change split."""
import fcntl
from pathlib import Path
import sys

import numpy as np

from qwen_rs.change_band import POLICIES, sources
from qwen_rs.change_union import choices
from scripts import change_component as study, change_calibration as cal, change_union_audit as votes
from scripts.map_data import ROOT, CD_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.transfer_audit import change, paired_change


OUT = ROOT/"cd-band"
REPORT = "a4dead935190a74e040563c5f42bf933973e93721c266881ac08270d5369c696"


def plan():
    require(checksum(study.OUT/"scores.json")==REPORT and parse(study.OUT/"plan.json")==study.plan(),
            "Unverified source experiment")
    return dict(report=REPORT, val=CD_SHA, n=22248, base=cal.REF, source="equal", arms=list(POLICIES),
                boundaries=[.001,.01], seed=42, repeats=2000,
                code={p:checksum(Path(p)) for p in ("scripts/change_band.py","qwen_rs/change_band.py",
                    "scripts/change_component.py","scripts/change_union_audit.py","scripts/transfer_audit.py")})


def inputs():
    audit = parse(study.OUT/"scores.json")
    _, rows = validation("change",training("change"))
    cal.check_split(parse(cal.OUT/"pairs.json"),{r["group"] for r in rows})
    _, binding = study.restore(checksum(study.OUT/"plan.json"))
    require(binding==audit["binding"] and audit["n"]==len(rows)==22248 and audit["val"]==CD_SHA,
            "Different source data")
    q, raw, _ = cal.records()
    data = {m:np.full_like(q,-1) for m in cal.screen.ARMS}
    seen = np.zeros(len(q),bool)
    for part in range(cal.PARTS):
        worker = study.control(part)
        hashes = {}
        for code, ids in cal.blocks(part,len(rows),16):
            path = study.OUT/f"val-{code}.json"
            block = parse(path)
            study.verify(block,ids,rows,binding,code,worker)
            hashes[path.name] = checksum(path)
            require(not seen[ids].any(),"Repeated pair")
            seen[ids] = True
            for m in data:
                data[m][ids] = [x["modes"]["equal"][m] for x in block["items"]]
        f = study.OUT/f"worker{part}.json"
        require(checksum(f)==audit["shards"][part] and parse(f)==hashes,"Changed source shard")
    require(seen.all() and np.array_equal(raw,data["raw"]),"Different raw expert")
    u = votes.union_counts(raw,data["region"],data["pixel"],data["joint"])
    take = choices(q[:,:2].sum(1),u[:,:2].sum(1),q[:,4])["union_agree"]
    prior = np.where(take[:,None],u,q)
    require(change(u)==audit["rows"]["equal"]["union"]["change"] and
            change(prior)==audit["rows"]["equal"]["union_agree"]["change"] and
            paired_change(q,prior)==audit["rows"]["equal"]["union_agree"]["vs_qwen"],
            "Source comparison not reproduced")
    return q, raw, u, prior


def replay(digest):
    q, raw, u, prior = inputs()
    stack = np.stack([q,raw,u],axis=1)
    # TP + FP is always the predicted area, independent of the target mask.
    sizes = stack[:,:,:2].sum(2)
    selected = sources(*sizes.T,q[:,4])
    require(tuple(selected)==POLICIES,"Unexpected policies")
    results = {}
    for k, idx in selected.items():
        v = stack[np.arange(len(q)),idx]
        area = v[:,:2].sum(1)
        original = sizes[:,0]
        require(np.array_equal(area>0,original>0) and all(
            not ((area*s>=q[:,4]) & (original*s<q[:,4])).any() for s in (100,1000)),
            "A response crossed an empty-scene limit")
        results[k] = dict(change=change(v), sources=np.bincount(idx,minlength=3).tolist(),
                          vs_qwen=paired_change(q,v), vs_control=paired_change(prior,v))
    return dict(plan=digest, component=REPORT, n=len(q), val=CD_SHA, rows=results)


def main(task):
    study.guard()
    require(task in ("prepare","score","check"),"Unknown task")
    OUT.mkdir(exist_ok=True)
    require(not (OUT/"stop").exists(),"Paused")
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        planfile = OUT/"plan.json"
        spec = plan()
        if task=="prepare" and not planfile.exists():
            write(planfile,spec)
        require(parse(planfile)==spec,"Plan changed")
        digest = checksum(planfile)
        print("Plan",digest,flush=True)
        if task=="prepare":
            return
        path = OUT/"scores.json"
        results = replay(digest)
        if task=="score" and not path.exists():
            write(path,results)
        require(parse(path)==results,"Report changed")
        print(task,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
