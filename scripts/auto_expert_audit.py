"""Replay opt-in task dispatch against complete, previously sealed Qwen and expert predictions."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import LAND, TEMPORAL, decide
from qwen_rs.change_agreement import use_expert
from qwen_rs.diagnostics import edge_counts
from qwen_rs.landcover import LABELS
from scripts import sam_code_check as maps, transfer_audit as trial, transfer_agreement as policy
from scripts import temporal_predict, code_predict, centered_land_predict
from scripts.extension_scores import FIELDS, masks, paired_masks
from scripts.map_data import ROOT, DIGEST, CD_SHA, SAT_SHA, key, target, training, validation, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require
from scripts.overnight import FOCUS
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"auto-experts"
JOBS = {"q_change":"e147041a80c191c7f29f21382127d60572130fafb2e7c7bf1cf0787ae319abb6",
        "p_all":"97873a889c2adc7b631d86ce145afe37f11f79c449627376c74d5c7ea88d6448",
        "q_all":"512d90f0844eca4cd258f738be59b6641058aa655c3fcfdc4d4c5238cbd30a30"}
MAP = "26c3889323e432e06679c77e60c5aac7d6093586aa8c27180c4a3b33d2303cb5"
ARM = "to_center_boundary"


def plan():
    maps.guard()
    require(not (OUT/"stop").exists() and checksum(maps.OUT/"audit.json")==MAP
            and parse(maps.OUT/"plan.json")==maps.plan(), "Changed map source or paused")
    m = parse(maps.OUT/"audit.json")
    require(checksum(maps.OUT/"index.json")==m["index"] and m["val"]==SAT_SHA and
            m["sam_weights"]["to_center"]==centered_land_predict.WEIGHTS and
            code_predict.SUPPORT[LAND]=="to_center" and code_predict.ARM=="code_boundary" and
            checksum(code_predict.OUT/"epoch.pt")==code_predict.WEIGHTS and
            checksum(policy.screen.SOURCE/"scores.json")==policy.SOURCE and
            temporal_predict.WEIGHT==checksum(ROOT/"change"/"expert.safetensors"), "Changed models")
    for job,h in JOBS.items():
        require(checksum(trial.OUT/(job+".json"))==h, "Different 4B review")
    files = ("qwen_rs/auto_experts.py","qwen_rs/change_agreement.py","mapping.py","scripts/expert_predict.py",
             "scripts/auto_expert_audit.py","scripts/transfer_audit.py","scripts/code_predict.py",
             "scripts/temporal_predict.py","scripts/extension_eval.py","scripts/extension_scores.py")
    return dict(sources=JOBS,land=MAP,change=policy.SOURCE,train=DIGEST,sat=SAT_SHA,cd=CD_SHA,
                arm=ARM,mode=LAND,temporal=TEMPORAL,policy="both",size=512,
                thresholds=dict(mask=.5,detection=.3,small=.01),code={p:checksum(Path(p)) for p in files})


def dispatched_land():
    root,rows = validation("land",training("land"))
    order = {k:str(i) for i,k in enumerate(sorted({r["group"] for r in rows}))}
    by_tile = defaultdict(list)
    for r in rows:
        by_tile[key(r)].append(r)
    index = parse(maps.OUT/"index.json")
    require(set(index)==set(by_tile) and len(index)==500, "Mismatched map tiles")
    stats = defaultdict(Counter)
    spatial = defaultdict(lambda:defaultdict(Counter))
    for tile,pair in by_tile.items():
        path = maps.OUT/(tile+".npz")
        require(len(pair)==2 and pair[0]["mask"]==pair[1]["mask"] and checksum(path)==index[tile],
                "Changed prediction or pairing")
        with np.load(path,allow_pickle=False) as f:
            code = f[ARM]
        require(code.shape==(512,512) and code.dtype==np.uint8 and code.max()<=10, "Wrong map")
        y = target(root,pair[0])
        valid = y!=255
        for r in pair:
            # Every query in both original 4B runs must be task-correct before this replay.
            text = (r["instruction"],f'把属于{r["query"]}的像素标出来。')
            choices = [decide("segment",p,[code.shape]) for p in text]
            require(choices[0]==choices[1] and choices[0][0]==LAND, "Unsupported wording")
            predicted = code==choices[0][1]
            label = r["foreground"]
            gold = y==label
            v = edge_counts(*map(torch.from_numpy,(predicted,gold,valid)))
            v.update(tp=int((predicted&gold).sum()),fp=int((predicted&~gold&valid).sum()),
                     fn=int((gold&~predicted).sum()),n=1,empty=int(not gold.any()),
                     empty_fp=int((predicted&valid).sum()) if not gold.any() else 0)
            stats[label].update(v)
            spatial[order[r["group"]]][LABELS[label]].update(v)
    scores = score_land(stats)
    ref = parse(maps.OUT/"audit.json")["rows"][ARM]
    require(all(scores[k]==ref[k] for k in scores) and
            all(stats[i]==ref["counts"][LABELS[i]] for i in range(1,11)), "Prompt dispatch diverged")
    groups = {g:{label:[v[k] for k in FIELDS] for label,v in group.items()} for g,group in spatial.items()}
    return dict(scores,groups=len(groups),n=len(rows),unique=len(index),wordings=2),groups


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
    segment,groups = dispatched_land()
    _,rows = validation("change",training("change"))
    require(len(rows)==22248 and all(decide("change",r["instruction"],[r["size"][::-1]]*len(r["images"]))[0]
                                     ==TEMPORAL for r in rows),"Unsupported binary change query")
    _,extra,_ = policy.screen.records()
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
        take = use_expert(q[:,0]+q[:,1],extra[:,0]+extra[:,1],q[:,4])[cfg["policy"]]
        selected = np.where(take[:,None],extra,q)
        effect["change"] = trial.paired_change(q,selected)
        ch = trial.change(selected)
        if job=="q_change":
            control = trial.OUT/"q_change-agreement.json"
            require(checksum(control)=="181c3c23ae791ead6e636f0d0b2a0fbbaebc8b7f4367330f765b3ee9dc37f73e"
                    and parse(control)["rows"]["both"]["change"]==ch,"Previous policy not reproduced")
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
        if stage=="run" and not path.exists():
            write(path,report)
        require(parse(path)==report, "Changed dispatch results")
        if stage=="check":
            write(OUT/"checked.json",dict(sha=checksum(path),train=DIGEST))
        print(stage,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
