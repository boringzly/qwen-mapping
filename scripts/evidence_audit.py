"""Paired evaluation of integrated RGB decoders. CPU only, no fitting or threshold selection."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from scripts import evidence_job as job, transfer_audit as audit
from scripts.evidence_job import CONTROL, ROOT, MAP, base
from scripts.land_transfer_audit import complete
from scripts.map_data import training, validation, write
from scripts.night import checksum, parse, require
from scripts.transfer_controls import localization

OUT = MAP/"evidence-audit"


def read(study,name,records,groups,truth):
    root = study.ROOT
    require(complete(root,name),"Wait for all phases")
    folder = root/name
    checked = parse(folder/"checked.json")
    require(checked==study.verified(name),"Checkpoint changed")
    sha = checked["sha256"]
    phases = {p:audit.read_phase(name,p,sha,root=root) for p in ("segment","change","legacy")}
    row = audit.segmentation(root,name,groups,truth)
    counts = audit.counts_by_id(folder)
    require(len(counts)==len(records)==22248 and counts.keys()=={r["id"] for r in records},
            "Different change set")
    values = np.asarray([counts[r["id"]] for r in records],np.int64)
    require(np.array_equal(values[:,4],[np.prod(r["size"]) for r in records]),"Different image sizes")
    change = audit.change(values)
    require(change["areas"]["small"]["n"]==3964 and change["areas"]["large"]["n"]==5681 and
            all(change[k]==phases["change"][k] for k in ("cd","small","small_miss","tiny_miss")),
            "Different change totals")
    row.update(weights=sha,change=change,detector=audit.detection(folder,phases["legacy"]["det"]),
               sha=checksum(folder/"change/result.json"),legacy=checksum(folder/"legacy/result.json"),
               records=checksum(folder/"change/review.jsonl"))
    if name==CONTROL:
        require(sha==job.WEIGHTS and checksum(audit.OUT/f"{name}.json")==job.REFERENCE and
                row==parse(audit.OUT/f"{name}.json")["rows"][name],"Original reference drift")
    return row,values


def compare(left,right,a,b,groups,old,new):
    effects = {}
    for view in audit.VIEWS:
        def bootstrap(labels):
            return audit.paired_masks(groups[view],labels,names=(old,new),
                                      contrasts=[(old,new)])[new+" − "+old]
        effects[view] = bootstrap(audit.FOCUS)
        # Use all regions, including those with no roads, to count off-target predictions.
        effects[view]["roads"] = bootstrap(["道路"])
        for i,metric in enumerate(("macro","edge")):
            for key,loc in (("seven",effects[view]),("by_class",effects[view]["roads"])):
                def score(r):
                    return (r[view][key] if key=="seven" else r[view][key]["道路"])[i]
                require(abs(100*(score(right)-score(left))-loc[metric][0])<1e-8,"Inconsistent mask delta")
    effects["change"] = audit.paired_change(a,b)
    effects["detector"] = 100*(right["detector"]["f1"]-left["detector"]["f1"])
    loc = localization(a,b)
    require(sum(map(sum,loc["matrix"]))==3964 and loc["gained_half"]-loc["lost_half"]==
            right["change"]["areas"]["small"]["half"]-left["change"]["areas"]["small"]["half"],
            "Small-change transitions disagree")
    return dict(effects=effects,localization=loc)


def main(action,name):
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available() and (name is None)==(action=="preflight"),
            "Expected CPU-only preflight or a finished job")
    plan = job.expected()
    require(parse(ROOT/"ready.json")==plan,"Changed plan")
    job.scale.validate()
    validation("land",training("land"))
    _,records = validation("change",training("change"))
    groups,truth = {v:{} for v in audit.VIEWS},{}
    old,a = read(base,CONTROL,records,groups,truth)
    if action=="preflight":
        # Reproduce a known comparison before accepting results from this queue.
        other = "q_land"
        prior,b = read(base,other,records,groups,truth)
        test = compare(old,prior,a,b,groups,CONTROL,other)
        print("Verified",CONTROL,other,test["effects"]["satellite"]["roads"],flush=True)
        return
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        new,b = read(job,name,records,groups,truth)
        files = ("evidence_audit","transfer_audit","transfer_controls","extension_scores",
                 "weekend_report","scale_change_audit","land_transfer_audit")
        result = dict(job=name,mode=job.JOBS[name],control=CONTROL,source=job.REFERENCE,
                      ready=checksum(ROOT/"ready.json"),code={k:checksum(Path(f"scripts/{k}.py")) for k in files},
                      train=plan["train"],sat=plan["sat"],cd=plan["cd"],steps=plan["steps"],
                      groups=79,n=len(records),rows={CONTROL:old,name:new},
                      **compare(old,new,a,b,groups,CONTROL,name))
        path = OUT/(name+".json")
        if action=="score" and not path.exists():
            write(path,result)
        require(parse(path)==result and job.expected()==plan,"Different comparison")
        print(action,name,checksum(path),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("preflight","score","check"))
    cli.add_argument("name",nargs="?",choices=job.LANES)
    params = cli.parse_args()
    main(params.action,params.name)
