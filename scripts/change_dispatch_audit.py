"""Replay prediction-only whole-mask routing. No image, label map or fitting step."""
import fcntl
from pathlib import Path
import sys

import numpy as np

from qwen_rs.change_dispatch import choose, POLICIES, QWEN, RAW, JOINT
from scripts import change_screen as screen, change_screen_precision as precision, rescue, scale
from scripts.map_data import ROOT, CD_SHA, DIGEST, training, validation, write
from scripts.map_specialist import score_change
from scripts.night import checksum, require, parse
from scripts.night_analysis import paired_iou
from scripts.scale_change_audit import counts_by_id, breakdown, transitions


OUT = ROOT/"cd-dispatch"
SOURCE = screen.OUT
N = 22248
REF = "adapt_query"
BASE = scale.ROOT/REF
FROZEN = "4e6695441b27f41a314f4540152416b7d00d8ab0aeb6e4c5b7b90f28cde860ba"
FIX = "3a5421206b2aa0a57ffa952502694bf0a5968a6167872deb7888bbf697d10276"


def plan():
    screen.guard()
    require(not (OUT/"stop").exists(), "Dispatch paused")
    require(precision.protocol()==parse(SOURCE/"precision.json") and
            checksum(SOURCE/"precision.json")==FIX and checksum(SOURCE/"inference.json")==FROZEN,
            "Changed change screen")
    report = ROOT/"scale-change-full.json"
    require(checksum(report)=="a53b838f1889bbf48ebc6058ca294812a77e4f1fc3d6151c63b9f3beeb721001",
            "Unknown 4B baseline")
    ref = parse(report)["rows"][REF]
    require(checksum(BASE/"change/result.json")==ref["sha"] and
            checksum(BASE/"final/rs.safetensors")==ref["recovery"]["weight"] and
            all((scale.ROOT/f"{REF}.{s}.done").is_file() for s in ("train","segment","change","legacy")),
            "Missing 4B measurements")
    return dict(source=FROZEN, fix=FIX, reference=REF, weight=ref["recovery"]["weight"],
                inputs=checksum(BASE/"change/review.jsonl"), val=CD_SHA, train=DIGEST, n=N,
                arms=list(POLICIES), mask_threshold=.5, small_area=.01, seed=42, repeats=2000,
                code={s:checksum(Path(s)) for s in ("qwen_rs/change_dispatch.py",
                      "scripts/change_dispatch_audit.py","scripts/scale_change_audit.py",
                      "scripts/night_analysis.py","scripts/rescue.py")})


def records():
    _, rows = validation("change", training("change"))
    audit = parse(SOURCE/"scores.json")
    fix = parse(SOURCE/"precision-report.json")
    require(audit["plan"]==precision.PLAN and audit["val"]==CD_SHA and audit["n"]==len(rows)==N and
            audit["inference"]==fix["inference"]==FROZEN and fix["precision"]==FIX and
            audit["shards"]==fix["shards"] and len(fix["shards"])==screen.PARTS,
            "Incomplete screen result")
    ref = counts_by_id(BASE)
    require(set(ref)=={r["id"] for r in rows}, "Unmatched images")
    q = np.array([ref[r["id"]] for r in rows],np.int64)
    data = {k:np.full_like(q,-1) for k in screen.ARMS}
    seen = np.zeros(N,bool)
    processed = ties = 0
    for part, sha in enumerate(fix["shards"]):
        worker = SOURCE/f"worker{part}.json"
        require(checksum(worker)==sha, "Changed shard")
        hashes = {}
        for path, ids in screen.chunks(rows,part):
            block = parse(path)
            screen.verify(block,ids,rows,FROZEN)
            hashes[path.name] = checksum(path)
            num, ntie = precision.check_precision(block,FIX)
            processed += num
            ties += ntie
            require(not seen[ids].any(), "Repeated case")
            seen[ids] = True
            for k in data:
                data[k][ids] = [r["counts"][k] for r in block["records"]]
        require(hashes==parse(worker), "Changed input batch")
    require(seen.all() and ties==fix["ties"] and processed==fix["new"]==N-fix["prior"],
            "Incorrect precision report")
    for k, v in {**data,REF:q}.items():
        require(np.array_equal(v[:,3:],q[:,3:]) and
                all(audit["rows"][k][field]==x for field,x in score_change(v).items()),
                "Different counts")
    return q, data["raw"], data["joint"]


def decisions(q, raw, joint):
    # TP + FP is exactly the predicted area for every possible target. No target
    # area or overlap is passed into choose(). Indexing selects whole masks.
    sizes = [x[:,0]+x[:,1] for x in (q,raw,joint)]
    return choose(*sizes,q[:,4])


def result():
    q, r, j = records()
    routing = decisions(q,r,j)
    require(tuple(routing)==POLICIES, "Policy drift")
    counts = np.stack((q,r,j),axis=1)
    p, n = q[:,3:].T
    small = (p>0) & (p*100<=n)
    large = p*100>n
    base = score_change(q)
    rows = {}
    for name, sel in routing.items():
        v = counts[np.arange(N),sel]
        require(np.array_equal(v[:,3:],q[:,3:]), "Changed mask size")
        stats = score_change(v)
        passed = all(stats[k]<=b for k,b in zip(rescue.LIMITS,rescue.BASELINE,strict=True))
        paired = np.stack((q[:,:3],v[:,:3]),axis=1)
        effects = {}
        for name_group, m in (("all",np.ones(N,bool)),("small",small),("large",large)):
            values = paired[m]
            effects[name_group] = [float(x[1]) for x in paired_iou(values[:,:,0],values.sum(2))]
        rows[name] = dict(**stats, large=breakdown(v[large,:3]), small_counts=breakdown(v[small,:3]),
                          passed=passed and stats["small_miss"]<875,
                          fp_no_increase=all(stats[k]<=base[k] for k in rescue.LIMITS),
                          sources=[int((sel==i).sum()) for i in (QWEN,RAW,JOINT)],
                          transition=transitions(q[small,:3],v[small,:3]), effects=effects)
    return dict(plan=checksum(OUT/"plan.json"),screen=checksum(SOURCE/"scores.json"),
                precision=checksum(SOURCE/"precision-report.json"),n=N,ref=base,rows=rows)


def main(task):
    require(task in ("prepare","run","audit"), "Unknown step")
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec = OUT/"plan.json"
        cfg = plan()
        if task=="prepare" and not spec.exists():
            write(spec,cfg)
        require(parse(spec)==cfg, "Different plan")
        print("Plan",checksum(spec),flush=True)
        if task=="prepare":
            return
        path = OUT/"scores.json"
        if task=="run" and path.exists():
            return
        data = result()
        if task=="run":
            write(path,data)
        else:
            require(parse(path)==data, "Different replay")
        print(task,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
