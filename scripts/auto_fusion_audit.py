"""Reproduce optional auto-fusion results from sealed checkpoints and predictions."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import decide, TEMPORAL
from qwen_rs.temporal_selection import decisions
from scripts import auto_expert_audit as original, fusion_change_predict as expert, temporal_audit as temporal
from scripts import transfer_audit as trial
from scripts.extension_scores import masks, paired_masks
from scripts.map_data import ROOT, DIGEST, CD_SHA, SAT_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.overnight import FOCUS
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"auto-fusion"
JOBS = {"q_land":"1c9d5a7b7fb34cc7e47de6f31e6935c79e5eff296d320f7780b91d072c2bdd63",**original.JOBS}
REFERENCE = "ff963a1202e65d41bc987e08a1b9dba009d6c53db72d624165ccef4e74919e5f"


def plan():
    temporal.guard()
    require(not (OUT/"stop").exists() and not (ROOT.parent/"transfer-v1"/"stop").exists(), "Paused")
    original.plan()
    require(checksum(ROOT/"temporal-selection"/"audit.json")==REFERENCE
            and checksum(temporal.OUT/"scores.json")=="2be46377c3a3f197b09cbccf843342ebcf26caadeba366e85232b6eacf80d077"
            and checksum(temporal.ev.OUT/"inference.json")==expert.FROZEN
            and checksum(temporal.ev.OUT/"epoch.pt")==expert.WEIGHTS
            and (expert.ARM,expert.MODE)==("joint","both_open"), "Different temporal policy")
    for job,h in JOBS.items():
        require(checksum(trial.OUT/(job+".json"))==h,"Different 4B source")
    files = ("mapping.py","scripts/expert_predict.py","scripts/fusion_change_predict.py",
             "scripts/auto_fusion_audit.py","scripts/auto_expert_audit.py","qwen_rs/auto_experts.py",
             "qwen_rs/temporal_selection.py","qwen_rs/change_agreement.py","scripts/transfer_audit.py")
    return dict(sources=JOBS,train=DIGEST,sat=SAT_SHA,cd=CD_SHA,reference=REFERENCE,
                land=original.MAP,arm=original.ARM,temporal=expert.WEIGHTS,decoder=expert.ARM,
                policy=expert.MODE,thresholds=dict(mask=.5,detection=.3,small=.01),
                code={p:checksum(Path(p)) for p in files})


def replay():
    cfg = plan()
    reports = {}
    for job in JOBS:
        data = trial.verify(job)
        require(data==parse(trial.OUT/(job+".json")), "Transfer inputs changed")
        v = reports[job] = data["rows"][job]
        # Reject non-perfect task logs. A single wrong route would require individual task records.
        for view in trial.VIEWS:
            require(v[view]["routed"]==v[view]["route"]["segment"]==v[view]["n"]==1000,
                    "Need per-instruction task predictions")
        require(v["detector"]["n"]==2784 and decide("detect","",())[0]=="boxes","Detection changed")
    print("Verified checkpoints, masks and detections",flush=True)
    segment,groups = original.dispatched_land()
    _,rows = validation("change",training("change"))
    require(len(rows)==22248 and all(decide("change",r["instruction"],[r["size"][::-1]]*len(r["images"]))[0]
                                     ==TEMPORAL for r in rows),"Unsupported binary change query")
    extra = temporal.read_pairs(rows,{k:temporal.SOURCE[k] for k in ("inference","validation")})[expert.ARM]
    prior = parse(ROOT/"temporal-selection"/"audit.json")["rows"]
    results = {}
    for job,v in reports.items():
        effect = {}
        for view in trial.VIEWS:
            source = parse(trial.map_joint.ROOT/"scores"/job/(view+".json"))
            _,before,_ = masks(source,trial.LABELS["satellite"])
            effect[view] = paired_masks({"qwen":before,"auto":groups},FOCUS,names=("qwen","auto"),
                                        contrasts=[("qwen","auto")])["auto − qwen"]
        # counts_by_id refuses any incorrectly routed sample. TP+FP is exactly predicted area.
        cases = counts_by_id(trial.map_joint.ROOT/job)
        q = np.asarray([cases[r["id"]] for r in rows],np.int64)
        require(np.array_equal(q[:,3:],extra[:,3:]) and trial.change(q)==v["change"],"Change set drift")
        take = decisions(q[:,0]+q[:,1],extra[:,0]+extra[:,1],q[:,4])[cfg["policy"]]
        selected = np.where(take[:,None],extra,q)
        effect["change"] = trial.paired_change(q,selected)
        ch = trial.change(selected)
        if job in prior:
            ref = prior[job][expert.ARM][expert.MODE]
            require(ref["n_expert"]==int(take.sum()) and ref["vs_qwen"]==effect["change"]
                    and all(ref["change"][k]==x for k,x in ch.items()),"Selection control mismatch")
        results[job] = dict(weights=v["weights"],change=ch,detector=v["detector"],effects=effect,
                            selected=int(take.sum()),cleared=int((take&(extra[:,0]+extra[:,1]==0)).sum()))
    return dict(plan=cfg,segment=segment,rows=results)


def main(stage):
    require(__debug__ and not torch.cuda.is_available() and stage in ("run","check"),"CPU replay only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = OUT/"audit.json"
        report = replay()
        require(plan()==report["plan"],"Changed replay sources")
        if stage=="run" and not path.exists():
            write(path,report)
        require(parse(path)==report, "Changed dispatch results")
        if stage=="check":
            write(OUT/"checked.json",dict(sha=checksum(path),train=DIGEST))
        print(stage,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
