"""Verify all three task routes for auto-compact on the same four auto-fusion controls."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import auto_fusion_audit as original, compact_change_predict as expert, temporal_review as review
from scripts.map_data import ROOT, DIGEST, write
from scripts.night import checksum, parse, require


OUT = ROOT/"auto-compact"
SOURCE = "f0b98156001735537d8e42b42706700399a14e0cf64eda9e3d6d36bcb19dc2fc"
PLAN = "1cadbd938cacaf12a73ba79cc2872a260f6cb08ed4c546720a3b1b4ceec95ead"


def plan():
    review.guard()
    require(not (OUT/"stop").exists() and expert.MODE=="compact" and
            checksum(original.OUT/"audit.json")==review.PARENT and
            checksum(review.OUT/"audit.json")==SOURCE and checksum(review.OUT/"plan.json")==PLAN and
            (review.OUT/"verified.sha256").read_text().splitlines()==
            [PLAN+"  plan.json",SOURCE+"  audit.json"],"Verify both parent studies first")
    config = original.plan()
    old = parse(original.OUT/"audit.json")["plan"]
    for name in ("mapping.py","scripts/expert_predict.py"):
        old["code"][name] = config["code"][name]
    require(config==old,"Changed original expert")
    files = ("scripts/compact_change_predict.py","scripts/auto_compact_audit.py",
             "scripts/check_auto_experts.py","qwen_rs/temporal_review.py")
    return dict(parent=review.PARENT,study=SOURCE,fusion=config,policy=expert.MODE,
                code={f:checksum(Path(f)) for f in files})


def replay():
    cfg = plan()
    source = original.replay()
    old = parse(original.OUT/"audit.json")
    require(source["plan"]==cfg["fusion"] and source["segment"]==old["segment"]
            and source["rows"]==old["rows"],"Changed auto-fusion values")
    sealed = parse(review.OUT/"audit.json")["rows"]
    audit = original.temporal
    rows = audit.panel()
    records = audit.read_pairs(rows,{k:audit.SOURCE[k] for k in ("inference","validation")})
    j,m = records["joint"],records["match"]
    results = {}
    for job,base in source["rows"].items():
        saved = sealed[job]
        require(saved["weights"]==base["weights"] and saved["det"]==base["detector"]["f1"],
                "Weights or boxes changed")
        cases = original.counts_by_id(original.trial.map_joint.ROOT/job)
        q = np.asarray([cases[r["id"]] for r in rows],np.int64)
        ids = review.choices(*[x[:,:2].sum(1) for x in (q,j,m)],q[:,4])[expert.MODE]
        chosen = np.stack([q,j,m],1)[np.arange(len(q)),ids]
        score = original.trial.change(chosen)
        effect = original.trial.paired_change(q,chosen)
        routes = np.bincount(ids,minlength=3).tolist()
        prior = saved["modes"][expert.MODE]
        require(score==prior["change"] and effect==prior["vs_qwen"] and routes==prior["routes"],
                "Replayed compact choices differ")
        results[job] = dict(change=score,weights=base["weights"],det=base["detector"]["f1"],routes=routes)
    require(plan()==cfg,"Source drift")
    return dict(plan=cfg,segment=source["segment"],rows=results)


def main(action):
    require(__debug__ and action in ("run","check") and not torch.cuda.is_available(),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report = replay()
        path = OUT/"audit.json"
        if action=="run" and not path.exists():
            write(path,report)
        require(parse(path)==report,"Report drift")
        if action=="check":
            write(OUT/"checked.json",dict(sha=checksum(path),train=DIGEST))
        print(action,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
