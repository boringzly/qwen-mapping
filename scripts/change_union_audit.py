"""Verify the two calibration studies and replay the OR-vote comparison on fixed pairs."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.change_dispatch import POLICIES
from qwen_rs.change_union import choices
from scripts import change_calibration as cal
from scripts.map_data import ROOT, CD_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.transfer_audit import change, paired_change


OUT = ROOT/"cd-union"
PLAN = "34e5d90bcbaa4b4d1292c7ea64cbef531522bdc9d29506711c5c220c66767524"
FROZEN = "75dfd1ac982fb9a2d720f5ec9d82a1fb419e30d4c9df4bd096134943e166defa"
ADDED = ("union", "union_agree", "union_trim")


def plan():
    cal.guard()
    require(not torch.cuda.is_available() and not (OUT/"stop").exists(), "CPU only or paused")
    require(checksum(cal.OUT/"plan.json")==PLAN and parse(cal.OUT/"plan.json")==cal.plan()
            and checksum(cal.OUT/"frozen.json")==FROZEN, "Unexpected classifiers")
    return dict(plan=PLAN, frozen=FROZEN, base=cal.REF, val=CD_SHA, n=22248, arms=list(ADDED),
                small_area=.01, seed=42, repeats=2000,
                code={p:checksum(Path(p)) for p in ("scripts/change_union_audit.py",
                    "qwen_rs/change_union.py","scripts/transfer_audit.py","scripts/change_calibration.py")})


def union_counts(raw, region, pixel, joint):
    """joint is region AND pixel. Inclusion-exclusion applies separately to TP and FP."""
    vals = [np.asarray(a) for a in (raw,region,pixel,joint)]
    if any(a.ndim!=2 or a.shape!=vals[0].shape or a.shape[1]!=5 or a.dtype.kind!="i"
           for a in vals):
        raise ValueError("Expected signed integer rows [tp,fp,fn,positive,pixels]")
    r, a, b, j = vals
    for x in vals:
        if (np.any(x<0) or not np.array_equal(x[:,3:],r[:,3:]) or np.any(x[:,3]!=x[:,0]+x[:,2])
                or np.any(x[:,3]+x[:,1]>x[:,4]) or np.any(x[:,:2]>r[:,:2]) or np.any(x[:,:2]<j[:,:2])):
            raise ValueError("Invalid subsets")
    out = r.copy()
    out[:,:2] = a[:,:2]+b[:,:2]-j[:,:2]
    if np.any(out[:,:2]>r[:,:2]):
        raise ValueError("Union outside original mask")
    out[:,2] = out[:,3]-out[:,0]
    return out


def evidence(rows, q, raw, audit):
    data = {k:{m:np.full_like(raw,-1) for m in cal.screen.ARMS} for k in cal.MODES}
    seen = np.zeros(len(rows),bool)
    for part in range(cal.PARTS):
        file = cal.OUT/f"worker{part}.json"
        hashes = {}
        for tag, ids in cal.blocks(part,len(rows),16):
            path = cal.OUT/f"val-{tag}.json"
            rec = parse(path)
            cal.verify(rec,ids,rows,FROZEN)
            hashes[path.name] = checksum(path)
            require(not seen[ids].any(), "Repeated pair")
            seen[ids] = True
            for k in data:
                for m in data[k]:
                    data[k][m][ids] = [v["modes"][k][m] for v in rec["items"]]
        require(checksum(file)==audit["shards"][part] and parse(file)==hashes, "Changed shard")
    require(seen.all(), "Incomplete calibration set")
    for k, masks in data.items():
        require(np.array_equal(raw,masks["raw"]), "Different raw specialist")
        stacked = np.stack((q,raw,masks["joint"]),1)
        for m, pick in cal.decisions(q,raw,masks["joint"]).items():
            masks[m] = stacked[np.arange(len(q)),pick]
        require(set(masks)==set(audit["rows"][k])==set((*cal.screen.ARMS,*POLICIES)), "Missing policy")
        u = masks["union"] = union_counts(raw,masks["region"],masks["pixel"],masks["joint"])
        # The two input sizes are predicted foreground counts, independent of the reference mask.
        for m, take in choices(q[:,:2].sum(1),u[:,:2].sum(1),q[:,4]).items():
            masks[m] = np.where(take[:,None],u,q)
    return data


def replay():
    file = cal.OUT/"scores.json"
    audit = parse(file)
    require(audit["plan"]==PLAN and audit["inference"]==FROZEN and audit["ref"]==cal.REF
            and audit["n"]==22248 and len(audit["shards"])==3, "Calibration incomplete")
    _, rows = validation("change",training("change"))
    cal.check_split(parse(cal.OUT/"pairs.json"),{v["group"] for v in rows})
    cal.restore(PLAN)
    q, raw, _ = cal.records()
    require(cal.score_change(q)==audit["base"], "Changed query baseline")
    data = evidence(rows,q,raw,audit)
    result = {}
    p,n = q[:,3:].T
    small = (p>0)&(100*p<=n)
    for k, masks in data.items():
        result[k] = {}
        for name,x in masks.items():
            row = change(x)
            row["fp_no_increase"] = all(row[f]<=audit["base"][f] for f in cal.LIMITS)
            if name not in ADDED:
                require(all(row[f]==v for f,v in audit["rows"][k][name].items()), "Calibration drift")
            row["vs_raw"] = cal.transitions(raw[small,:3],x[small,:3])
            row["vs_qwen"] = cal.transitions(q[small,:3],x[small,:3])
            result[k][name] = row
    require(result["seen"]["raw"]==result["fresh"]["raw"] and
            result["seen"]["raw_agree"]==result["fresh"]["raw_agree"], "Changed control arms")
    for name,v in data["fresh"].items():
        if name in ("raw","raw_agree"):
            continue
        if name in ADDED:
            effects = dict(vs_seen=paired_change(data["seen"][name],v),vs_qwen=paired_change(q,v))
        else:
            effects = audit["contrasts"][name]
            for code,base in (("vs_seen",data["seen"][name]),("vs_qwen",q)):
                require(cal.compare(base,v)==effects[code], "Changed paired estimates")
        result["fresh"][name]["effects"] = effects
    return dict(plan=checksum(OUT/"plan.json"),calibration=checksum(file),base=change(q),
                rows=result,n=len(rows),val=CD_SHA)


def main(mode):
    torch.set_num_threads(2)
    require(mode in ("prepare","run","check"), "Unknown step")
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec = plan()
        path = OUT/"plan.json"
        if mode=="prepare" and not path.exists():
            write(path,spec)
        require(parse(path)==spec, "Different experiment")
        print("Plan",checksum(path),flush=True)
        if mode=="prepare":
            return
        path = OUT/"scores.json"
        data = replay()
        if mode=="run" and not path.exists():
            write(path,data)
        require(parse(path)==data, "Changed replay")
        print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
