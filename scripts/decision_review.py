"""Paired review of Qwen small-mask changes with a second, frozen area estimate."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.change_agreement import use_expert
from qwen_rs.change_review import POLICIES, review
from scripts import auto_expert_audit as auto, change_expert_audit as prior
from scripts import temporal_audit as fusion, transfer_audit as trial
from scripts.map_data import CD_SHA, DIGEST, ROOT, key, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


AUTO = "24e7c8c77379a81ec0f897a7485501530ccbc2148739dbf1b8a79da56c49116f"
FUSION = "61fabd3da6931d00f4ea75885e79388f31a555a23acacdfba1bfeca5d21a3da8"
SOURCES = ("rgb_vae","match")


def guard(folder):
    prior.study.guard()
    require(not any((p/"stop").exists() for p in (folder,prior.OUT,auto.OUT,trial.OUT)), "Paused")
    if folder.name.endswith("match"):
        fusion.guard()


def plan(source):
    require(source in SOURCES and checksum(auto.OUT/"audit.json")==AUTO and
            parse(auto.OUT/"checked.json")==dict(sha=AUTO,train=DIGEST) and
            parse(auto.OUT/"audit.json")["plan"]==auto.plan(),"Changed automatic control")
    require(prior.plan()==parse(prior.OUT/"plan.json") and
            checksum(prior.OUT/"plan.json")==fusion.PRIOR["plan"] and
            checksum(prior.OUT/"scores.json")==fusion.PRIOR["scores"],"Different RGB/VAE experiment")
    if source=="match":
        require(checksum(fusion.OUT/"plan.json")==FUSION and parse(fusion.OUT/"plan.json")==fusion.plan(),
                "Different temporal plan")
    files = ("qwen_rs/change_review.py","qwen_rs/change_agreement.py","scripts/decision_review.py",
             "scripts/auto_expert_audit.py","scripts/change_expert_audit.py","scripts/transfer_audit.py",
             "scripts/temporal_audit.py","scripts/scale_change_audit.py","scripts/run_decision_review.sh")
    return dict(train=DIGEST,val=CD_SHA,n=22248,base=AUTO,models=auto.JOBS,proposal=prior.SCREEN,
                reviewer=source,source=FUSION if source=="match" else fusion.PRIOR["scores"],
                policies=list(POLICIES),threshold=.5,small=.01,seed=42,repeats=2000,
                code={p:checksum(Path(p)) for p in files})


def second(source,rows):
    if source=="rgb_vae":
        audit = parse(prior.OUT/"scores.json")
        data = prior.read_pairs(rows,audit["inference"])
        digest = checksum(prior.OUT/"scores.json")
        require(digest==fusion.PRIOR["scores"],"Different RGB/VAE digest")
    else:
        proof = (fusion.OUT/"verified.sha256").read_text().splitlines()
        names = ("plan.json","scores.json","../cd-fusion/scores.json","../cd-fusion/inference.json")
        require(proof==[checksum(fusion.OUT/f)+"  "+f for f in names],"Unverified temporal audit")
        audit = parse(fusion.OUT/"scores.json")
        require(audit["plan"]==FUSION and audit["source"]==checksum(fusion.study.OUT/"scores.json") and
                audit["val"]==CD_SHA and audit["n"]==len(rows),"Wrong temporal audit")
        config = {k:fusion.SOURCE[k] for k in ("inference","validation")}
        data = fusion.read_pairs(rows,config)
        digest = checksum(fusion.OUT/"scores.json")
    ref = audit["rows"][source]
    require(all(ref[k]==v for k,v in trial.change(data[source]).items()), "Reviewer metrics changed")
    return data[source],digest


def model(job,rows):
    file = trial.OUT/(job+".json")
    saved = parse(file)["rows"][job]
    root = trial.map_joint.ROOT
    folder = root/job
    require(checksum(file)==auto.JOBS[job] and checksum(folder/"change/review.jsonl")==saved["records"] and
            checksum(folder/"final/rs.safetensors")==saved["weights"] and
            all((root/f"{job}.{step}.done").is_file() for step in ("train","segment","change","legacy")),
            "Different or unfinished 4B checkpoint")
    ordered = counts_by_id(folder)
    require(set(ordered)=={r["id"] for r in rows}, "Changed validation keys")
    a = np.asarray([ordered[r["id"]] for r in rows],np.int64)
    require(trial.change(a)==saved["change"], "4B metrics differ")
    return a,saved


def compare(q,first,second,control):
    require(q.shape==first.shape==second.shape==(22248,5) and
            all(np.array_equal(x[:,3:],q[:,3:]) for x in (first,second)), "Unmatched reference masks")
    # Each sum of TP and FP is exactly the predicted area, even for zero overlap.
    a,b,c = (v[:,:2].sum(1) for v in (q,first,second))
    choice = use_expert(a,b,q[:,4])
    take = choice["both"]
    old = np.where(take[:,None],first,q)
    require(trial.change(old)==control["change"] and int(take.sum())==control["selected"] and
            int(choice["confirm"].sum())==control["cleared"], "Original routing changed")
    decisions = review(a,b,c,q[:,4])
    require(tuple(decisions)==POLICIES and np.array_equal(decisions["both"],decisions["clear"]&decisions["shrink"])
            and np.array_equal(take,decisions["clear"]|decisions["shrink"]),"Inconsistent actions")
    results = {}
    for name,keep in decisions.items():
        require(not (keep&~take).any(),"Added a new replacement")
        out = np.where(keep[:,None],first,q)
        changed = take & ~keep
        require(np.all(out[:,:2].sum(1)<=a) and np.all(out[:,:2].sum(1)>=old[:,:2].sum(1)),
                "Violation of area contract")
        results[name] = dict(retained=int(changed.sum()),clear=int((changed&(b==0)).sum()),
                             shrink=int((changed&(b>0)).sum()),change=trial.change(out),
                             vs_control=trial.paired_change(old,out),vs_qwen=trial.paired_change(q,out))
    for field in ("small_miss","fp","small_fp","any_empty","empty_fp"):
        v = [results[k]["change"][field] for k in POLICIES]
        require(v[0]+v[1]==v[2]+control["change"][field], "Disjoint actions do not add up")
    return results


def run(source,folder,digest):
    train = training("change")
    _,rows = validation("change",train)
    require(len(rows)==len(set(map(key,rows)))==22248 and set(map(key,train)).isdisjoint(map(key,rows)),
            "Duplicate or reused pairs")
    if source=="match":
        require(rows==fusion.panel(), "Different held-out set")
    _,first,_ = prior.screen.records()
    reviewer,meta = second(source,rows)
    controls = parse(auto.OUT/"audit.json")["rows"]
    results = {}
    for job in auto.JOBS:
        guard(folder)
        q,saved = model(job,rows)
        control = controls[job]
        require(saved["weights"]==control["weights"] and saved["detector"]==control["detector"],
                "Different original model")
        results[job] = compare(q,first,reviewer,control)
    return dict(plan=digest,base=AUTO,reviewer=source,source=meta,train=DIGEST,val=CD_SHA,n=len(rows),rows=results)


def main(source,stage):
    require(__debug__ and source in SOURCES and stage in ("prepare","score","check") and
            not torch.cuda.is_available(),"CPU only")
    torch.set_num_threads(2)
    folder = ROOT/("decision-"+source)
    folder.mkdir(exist_ok=True)
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(folder)
        cfg = plan(source)
        p = folder/"plan.json"
        if stage=="prepare" and not p.exists():
            write(p,cfg)
        require(parse(p)==cfg,"Plan changed")
        print("Plan",source,checksum(p),flush=True)
        if stage=="prepare":
            return
        result = run(source,folder,checksum(p))
        guard(folder)
        path = folder/"audit.json"
        if stage=="score" and not path.exists():
            write(path,result)
        require(result==parse(path),"Replay differs")
        print("Verified",source,checksum(path),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
