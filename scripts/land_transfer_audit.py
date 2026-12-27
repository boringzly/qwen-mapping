"""Validate the separate land-only training queue against q_land. Never start or resume jobs."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from scripts import land_transfer as land, transfer_audit as audit
from scripts.map_data import CD_SHA, DIGEST, ROOT, SAT_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.transfer_controls import localization


OUT = ROOT/"land-transfer-audit"
PLAN = "ac27a70fe145ba68da0a600f6e6ff55f145981e0eec81f1f6f49be94c0298e88"
CONTROL = "q_land"
PHASES = ("train","segment","change","legacy")


def complete(root,name):
    return (root/f"{name}.state").is_file() and (root/f"{name}.state").read_text().strip()=="complete" and all(
        (root/f"{name}.{stage}.done").is_file() for stage in PHASES)


def plan():
    ready = land.ROOT/"ready.json"
    require(checksum(ready)==PLAN and parse(ready)==land.expected(), "Wrong land-only queue")
    require(checksum(audit.OUT/(CONTROL+".json"))==land.REFERENCE and
            complete(land.transfer.ROOT,CONTROL), "Incomplete control")
    cfg = land.transfer.JOBS[CONTROL]
    require(cfg==("adapt_query","land",.3,"1.5e-6") and all(land.JOBS[k][0]==cfg[0] and
            land.JOBS[k][3]==cfg[3] for k in land.JOBS), "Changed comparison conditions")
    files = ("scripts/land_transfer_audit.py","scripts/transfer_audit.py","scripts/transfer_controls.py",
             "scripts/weekend_report.py","scripts/scale_change_audit.py","scripts/extension_scores.py")
    return dict(train=DIGEST,sat=SAT_SHA,cd=CD_SHA,ready=PLAN,control=CONTROL,source=land.REFERENCE,
                steps=land.transfer.STEPS,groups=79,n=22248,code={k:checksum(Path(k)) for k in files})


def load(name,rows,groups,truth):
    root,spec = (land.transfer.ROOT,land.transfer.JOBS) if name==CONTROL else (land.ROOT,land.JOBS)
    require(complete(root,name),"Wait for training and all validations")
    folder = root/name
    rec = land.transfer.verified(name,root=root,jobs=spec)
    sha = checksum(folder/"final/rs.safetensors")
    require(parse(folder/"checked.json")==rec and rec["sha256"]==sha,"Different training weights")
    checked = {k:audit.read_phase(name,k,sha,root=root) for k in PHASES[1:]}
    out = audit.segmentation(root,name,groups,truth)
    pairs = audit.counts_by_id(folder)
    require(len(rows)==len(pairs)==22248 and set(pairs)=={r["id"] for r in rows},"Incomplete panel")
    v = np.array([pairs[r["id"]] for r in rows],np.int64)
    require(np.array_equal(v[:,4],[np.prod(r["size"]) for r in rows]),"Native grid changed")
    ch = audit.change(v)
    require(all(ch[k]==checked["change"][k] for k in ("cd","small","small_miss","tiny_miss"))
            and ch["areas"]["small"]["n"]==3964 and ch["areas"]["large"]["n"]==5681,
            "Different change counts")
    out.update(weights=sha,change=ch,detector=audit.detection(folder,checked["legacy"]["det"]),
               sha=checksum(folder/"change/result.json"),legacy=checksum(folder/"legacy/result.json"),
               records=checksum(folder/"change/review.jsonl"))
    if name==CONTROL:
        require(out==parse(audit.OUT/(CONTROL+".json"))["rows"][CONTROL],"Different q_land baseline")
    return out,v


def assess(name,prior,values,records,cfg,reference_groups,reference_truth):
    control = CONTROL
    left,a = prior,values
    groups = {k:{control:reference_groups[k][control]} for k in audit.VIEWS}
    truth = dict(reference_truth)
    right,b = load(name,records,groups,truth)
    effects = {}
    for view in audit.VIEWS:
        e = audit.paired_masks(groups[view],audit.FOCUS,names=(control,name),contrasts=[(control,name)])
        effects[view] = e[name+" − "+control]
        for i,k in enumerate(("macro","edge")):
            require(abs(100*(right[view]["seven"][i]-left[view]["seven"][i])-effects[view][k][0])<1e-8,
                    "Incorrect spatial comparison")
    effects["change"] = audit.paired_change(a,b)
    effects["detector"] = 100*(right["detector"]["f1"]-left["detector"]["f1"])
    loc = localization(a,b)
    require(loc["gained_half"]-loc["lost_half"]==right["change"]["areas"]["small"]["half"]-
            left["change"]["areas"]["small"]["half"] and sum(map(sum,loc["matrix"]))==3964,
            "Inconsistent localization")
    return dict(**cfg,job=name,settings=list(land.JOBS[name]),rows={control:left,name:right},
                effects=effects,localization=loc)


def main(action,jobs):
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available() and (action=="preflight")==(not jobs),
            "Use preflight alone or specify completed jobs on CPU")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg = plan()
        require(all(complete(land.ROOT,k) for k in jobs),"Wait for all four completion markers")
        validation("land",training("land"))
        _,records = validation("change",training("change"))
        groups,truth = {k:{} for k in audit.VIEWS},{}
        control,values = load(CONTROL,records,groups,truth)
        print("Control verified",land.REFERENCE,flush=True)
        for name in jobs:
            result = assess(name,control,values,records,cfg,groups,truth)
            require(cfg==plan(), "Modified evaluation")
            path = OUT/(name+".json")
            if action=="score" and not path.exists():
                write(path,result)
            require(parse(path)==result,"Report differs")
            print(action,name,checksum(path),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("preflight","score","check"))
    cli.add_argument("jobs",nargs="*")
    opt = cli.parse_args()
    require(set(opt.jobs)<=set(land.JOBS) and len(opt.jobs)==len(set(opt.jobs)),"Unknown or duplicate run")
    main(opt.action,opt.jobs)
