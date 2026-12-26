"""Reproducible training-only shift estimates. Does not read validation labels or model outputs."""
from collections import defaultdict
import fcntl
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

from qwen_rs import land_offsets as core
from scripts.map_data import DATA,DIGEST,ROOT,key,rgb,target,training,write
from scripts.night import checksum,parse,require


OUT = ROOT/"land-offsets"
TOTAL = 9100


def guard():
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    return dict(train=DIGEST,n=TOTAL,radius=core.RADIUS,support=core.SUPPORT,
                diff=core.MAX_DIFF,gain=core.MIN_GAIN,
                code={p:checksum(Path(p)) for p in ("qwen_rs/land_offsets.py","scripts/land_offsets.py",
                                                     "scripts/map_data.py")})


def scan(r):
    guard()
    require(r["split"]=="train" and r["task"]=="segment" and r["dataset"]=="land-cover-v2" and
            len(r["images"])==1,"Requires a satellite training tile")
    return key(r),core.measure(rgb(DATA,r)[0],target(DATA,r))


def summary(rows,samples):
    require(len(samples)==len(rows)==TOTAL and {key(r) for r in rows}==set(samples),"Missing samples")
    by_group = defaultdict(list)
    for row in rows:
        require(row["split"]=="train","Non-training data")
        by_group[row["group"]].append(samples[key(row)])
    require(len(by_group)==414,"Unexpected training groups")
    eligible = [x for x in samples.values() if x["eligible"]]
    hits = [x for x in eligible if x["accepted"]]
    require(len(hits)>0,"No reliable nonzero shifts")
    def summarize(part):
        delta = np.array([x["offset"] for x in part])
        return dict(n=len(part),median=np.median(delta,0).tolist(),q10=np.percentile(delta,10,0).tolist(),
                    q90=np.percentile(delta,90,0).tolist(),up=int((delta[:,0]<0).sum()),
                    down=int((delta[:,0]>0).sum()),at_least_3=int((abs(delta).max(1)>=3).sum()),
                    at_least_6=int((abs(delta).max(1)>=6).sum()))
    def contrasts(part):
        return np.array([[np.mean(x[k]) for k in ("origin","other","reverse")] for x in part])
    # Estimate on ALL eligible tiles before screening on agreement or gain.
    scores = contrasts(eligible)
    block = [contrasts(part).mean(0) for group in sorted(by_group)
             if (part:=[x for x in by_group[group] if x["eligible"]])]
    diffs = np.array(block)[:,1]-np.array(block)[:,0]
    sampled = np.random.default_rng(1243).choice(diffs,(2000,len(diffs))).mean(1)
    reliable = [[x["offset"] for x in group if x["accepted"]] for group in by_group.values()]
    centers = np.array([np.median(g,0) for g in reliable if len(g)>=3])
    return dict(n=TOTAL,train=DIGEST,groups=len(by_group),eligible=summarize(eligible),
                consistent=sum(x["consistent"] for x in eligible),accepted=summarize(hits),
                scores=dict(zip(("origin","other","reverse"),scores.mean(0).tolist())),
                held_out_better=int((scores[:,1]>scores[:,0]).sum()),groups_eligible=len(block),
                groups_positive=int((diffs>0).sum()),group_gain=float(diffs.mean()),
                group_interval=np.percentile(sampled,[2.5,97.5]).tolist(),
                groups_with_hits=sum(bool(g) for g in reliable),groups_with_3=len(centers),
                median_group_center=np.median(centers,0).tolist() if len(centers) else None)


def main(task):
    require(__debug__ and task in ("scan","check"),"Expected scan or check")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        rows = training("land")
        path = OUT/"plan.json"
        dest = OUT/"private-index.json"
        report = OUT/"audit.json"
        if task=="scan" and not path.exists():
            write(path,plan())
        require(parse(path)==plan(),"Changed offset plan")
        print("Plan",checksum(path))
        if (OUT/"checked.json").exists() and task=="scan":
            require(parse(OUT/"checked.json")==dict(audit=checksum(report),index=checksum(dest),
                                                     plan=checksum(path)),"Changed files")
            return
        entries = {}
        with Pool(8) as pool:
            for i,(k,result) in enumerate(pool.imap(scan,rows,chunksize=12),1):
                entries[k] = result
                if i%500==0 or i==TOTAL:
                    print(task,i,TOTAL,flush=True)
        result = dict(summary(rows,entries),plan=checksum(path))
        if task=="scan":
            write(dest,entries)
            write(report,result)
        else:
            require(parse(dest)==entries and parse(report)==result,"Offset replay failed")
            write(OUT/"checked.json",dict(audit=checksum(report),index=checksum(dest),plan=checksum(path)))
            print("Verified",checksum(report))


if __name__=="__main__":
    main(sys.argv[1])
