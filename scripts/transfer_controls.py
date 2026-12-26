"""Paired marginal effects of adding a teacher or changing its weight, with the decoder fixed."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from scripts import map_joint, transfer_audit as audit
from scripts.extension_scores import paired_masks
from scripts.map_data import CD_SHA, DIGEST, ROOT, SAT_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.overnight import FOCUS
from scripts.scale_change_audit import counts_by_id


OUT = ROOT / "transfer-controls"
# Left-hand runs are prior, same-architecture controls. Separate higher-LR and
# higher-weight comparisons so a change of supervision never absorbs an LR change.
CONTROLS = {
    "both": ("land", "change"),
    "all": ("both", "sam"),
    "strong": ("both",),
    "visual_kd": ("both", "vision"),
    "light": ("both",),
    "edge_kd": ("all", "strong"),
    "visual_all": ("all", "visual_kd"),
}
TARGETS = {prefix+k:tuple(prefix+v for v in refs)
           for prefix in ("p_", "q_") for k,refs in CONTROLS.items()}


def difference(before, after):
    require(before in TARGETS[after], "Unplanned comparison")
    a, b = map_joint.JOBS[before], map_joint.JOBS[after]
    require(a[0] == b[0], "Different decoder")
    changes = [name for i,name in enumerate(("mode","weight","vision_lr"),1) if a[i] != b[i]]
    if a[1] is None:
        require(a[2] == 0 and b[1] == "both" and a[3] == b[3], "Invalid unsupervised control")
        return "mode"
    require(len(changes)==1, "Several independent settings changed")
    return changes[0]


def localization(a,b):
    """Separate masks crossing IoU 0.5 from one-pixel recoveries and total misses."""
    require(a.shape==b.shape and a.ndim==2 and a.shape[1]==5
            and np.array_equal(a[:,3:],b[:,3:]), "Unpaired truths")
    pos,n = a[:,3:].T
    small = (pos>0)&(100*pos<=n)
    def bins(counts):
        t,f,g = counts[small,:3].T
        require(np.array_equal(t+g,pos[small]) and (counts[small,:3]>=0).all()
                and (t+f+g<=n[small]).all(), "Invalid small change counts")
        return ((t>0).astype(int)+(10*t>=t+f+g)+(2*t>=t+f+g))
    left,right = bins(a),bins(b)
    matrix = np.bincount(4*left+right,minlength=16).reshape(4,4)
    return dict(matrix=matrix.tolist(), gained_half=int(matrix[:3,3].sum()), lost_half=int(matrix[3,:3].sum()),
                gained_reached=int(matrix[:2,2:].sum()), lost_reached=int(matrix[2:,:2].sum()))


def load(name, ids, groups, truth):
    path = audit.OUT/(name+".json")
    require(path.is_file(), "Missing completed transfer audit: "+name)
    record = parse(path)
    require(audit.verify(name)==record, "Different transfer replay: "+name)
    metrics = record["rows"][name]
    seg = audit.segmentation(map_joint.ROOT,name,groups,truth)
    require(all(metrics[k]==v for k,v in seg.items()), "Changed segmentation")
    rows = counts_by_id(map_joint.ROOT/name)
    require(set(rows)==set(ids) and len(ids)==22248, "Unmatched change cases")
    values = np.asarray([rows[i] for i in ids],np.int64)
    require(audit.change(values)==metrics["change"], "Changed change masks")
    return dict(hash=checksum(path),data=metrics,values=values,base=record["rows"][record["base"]])


def compare(before,after,stored,groups):
    a,b = stored[before],stored[after]
    require(a["base"]==b["base"], "Different reference run")
    field = difference(before,after)
    effects = {}
    for view in audit.VIEWS:
        effects[view] = paired_masks(groups[view],FOCUS,names=(before,after),
            contrasts=[(before,after)])[after+" − "+before]
        for i,term in enumerate(("macro","edge")):
            require(abs(effects[view][term][0]-100*(b["data"][view]["seven"][i]
                    -a["data"][view]["seven"][i]))<1e-9, "Inconsistent satellite contrast")
    effects["change"] = ch = audit.paired_change(a["values"],b["values"])
    loc = localization(a["values"],b["values"])
    left,right = (r["data"]["change"]["areas"]["small"] for r in (a,b))
    m = np.asarray(loc["matrix"])
    require(m.sum()==left["n"]==right["n"]==3964 and m[0,0]==ch["transition"]["both_missed"]
            and m[:,0].sum()==right["miss"] and m[0,:].sum()==left["miss"]
            and m[0,3]==ch["transition"]["gain"][3] and m[3,0]==ch["transition"]["loss"][3]
            and all(loc["gained_"+k]-loc["lost_"+k]==right[k]-left[k] for k in ("reached","half")),
            "Small change transitions disagree")
    effects["detector"] = 100*(b["data"]["detector"]["f1"]-a["data"]["detector"]["f1"])
    return dict(field=field, effects=effects, localization=loc)


def run(jobs,check=False):
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available(), "Use the CPU image")
    required = sorted({k for j in jobs for k in (*TARGETS[j],j)})
    require(all((audit.OUT/(k+".json")).is_file() for k in required), "Wait for all prerequisite audits")
    OUT.mkdir(exist_ok=True)
    with (OUT/"controls.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _,val = validation("change",training("change"))
        ids = [r["id"] for r in val]
        groups,truth = {v:{} for v in audit.VIEWS},{}
        stored = {name:load(name,ids,groups,truth) for name in required}
        for job in jobs:
            controls = {ref:compare(ref,job,stored,groups) for ref in TARGETS[job]}
            report = dict(job=job,train=DIGEST,cd=CD_SHA,sat=SAT_SHA,steps=map_joint.STEPS,
                          code=checksum(Path("scripts/transfer_controls.py")),groups=79,n=22248,
                          sources={k:stored[k]["hash"] for k in (*TARGETS[job],job)},controls=controls)
            path = OUT/(job+".json")
            if not check and not path.exists():
                write(path,report)
            require(parse(path)==report, "Different matched effects")
            print("Verified",job,checksum(path),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("jobs",nargs="+",choices=tuple(TARGETS))
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    run(args.jobs,args.check)
