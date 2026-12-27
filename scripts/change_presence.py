"""Recount the 128 study, then audit empty-mask transitions without selecting on truth."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import TEMPORAL, decide
from qwen_rs.change_presence import MODES, select
from scripts import change_size as previous
from scripts.map_data import ROOT, training, validation, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id


OUT = ROOT/"cd-presence"
PARENT = "651ba2631a77d1e446d44878d91a2e4d05dffd9961b493f2d081beda5e83c44c"
REF = "37abbf22842769714c674dd098858d82e00195351caaf78fe74ae6dd25d0c04d"
CHECK = "0743ecf2c87ea74a0d0dcf239572d5717c2d786c27360bb33bc2ce31bb7b1de3"
trial,vision,ref = previous.trial,previous.vision,previous.ref


def guard():
    previous.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    guard()
    cfg = previous.plan()
    require(parse(previous.OUT/"plan.json")==cfg and checksum(previous.OUT/"plan.json")==PARENT and
            checksum(previous.OUT/"audit.json")==REF and checksum(previous.OUT/"checked.json")==CHECK and
            parse(previous.OUT/"checked.json")==dict(plan=PARENT,sha=REF), "Unexpected control")
    files = ("scripts/change_presence.py","qwen_rs/change_presence.py","mapping.py","scripts/expert_predict.py")
    return dict(cfg,reference=REF,source_plan=PARENT,modes=list(MODES),
                primary="p_visual_kd stable - compact",code={**cfg["code"],**{p:checksum(Path(p)) for p in files}})


def transitions(b,z):
    # Counting only after selection. An original hit becoming a miss can be blank or off-target.
    pos,n = b[:,3:].T
    small = (pos>0)&(pos*100<=n)
    hit = small & (b[:,0]>0)
    miss = small & (b[:,0]==0)
    after = z[:,:2].sum(1)
    before = b[:,:2].sum(1)
    return dict(lost_blank=int((hit&(after==0)).sum()),lost_disjoint=int((hit&(after>0)&(z[:,0]==0)).sum()),
                gained_blank=int((miss&(before==0)&(z[:,0]>0)).sum()),
                gained_disjoint=int((miss&(before>0)&(z[:,0]>0)).sum()))


def compare(q,base,maps,expected):
    control,equal = maps["control"],maps["equal"]
    grids = (base,control,equal)
    require(all(np.array_equal(x[:,3:],q[:,3:]) for x in grids),"Different image or target support")
    sizes = [x[:,:2].sum(1) for x in (q,*grids)]
    decisions = select(*sizes,q[:,4])
    raw = np.stack(grids,1)
    picked = {k:raw[np.arange(len(q)),i] for k,i in decisions.items()}
    keep = sizes[0]*100<=q[:,4]
    stats = {}
    for k,z in picked.items():
        guard()
        require(np.array_equal(z[keep],base[keep]) and (decisions[k][keep]==0).all(),"Changed small Qwen cases")
        v = trial.change(z)
        pair = trial.paired_change(base,z)
        loc = vision.controls.localization(base,z)
        routes = np.bincount(decisions[k],minlength=3).tolist()
        counts = transitions(base,z)
        require(counts["lost_blank"]+counts["lost_disjoint"]==pair["transition"]["loss"][0] and
                counts["gained_blank"]+counts["gained_disjoint"]==pair["transition"]["gain"][0],
                "Unaccounted small-change transitions")
        if k=="confirm":
            require(all(expected["modes"][k][f]==x for f,x in
                        (("change",v),("vs_base",pair),("routes",routes),("localization",loc))),
                    "Different confirm result")
        else:
            require(counts["lost_blank"]==0,"Lost a nonempty response to blank")
        a = z[:,:2].sum(1)
        if k in ("stable","shrink"):
            require(np.array_equal(a>0,sizes[1]>0) and not counts["gained_blank"] and
                    not pair["empty"]["added"] and not pair["empty"]["removed"],"Presence changed")
        if k=="shrink":
            require((a<=sizes[1]).all() and all(pair["fp_delta"][f]<=0 for f in
                    ("any_empty","medium_empty","large_empty","empty_fp")), "Increased blank-image footprint")
        stats[k] = dict(change=v,vs_base=pair,vs_confirm=trial.paired_change(picked["confirm"],z),
                        localization=loc,routes=routes,transitions=counts)
    return stats


def score():
    old = parse(previous.OUT/"audit.json")
    parent = ref.parent_report()
    rows = ref.study.audit.panel()
    root,val = validation("change",training("change"))
    require(len(rows)==22248 and rows==val and all(
        decide("change",r["instruction"],[r["size"][::-1]]*len(r["images"]))[0]==TEMPORAL for r in rows),
        "Changed dispatch")
    frozen = ref.study.audit.read_pairs(rows,{k:ref.study.audit.SOURCE[k] for k in ("inference","validation")})
    maps,shards = ref.ev.counts(root,rows,ref.FROZEN)
    require(shards==parent["shards"] and np.array_equal(maps["joint"],frozen["joint"]) and
            all(trial.change(x)==parent["rows"][k]["change"] for k,x in maps.items()),"Different mask inputs")
    result = {}
    for job in previous.SOURCES:
        guard()
        source = trial.verify(job)
        require(source==parse(trial.OUT/(job+".json")), "Changed source")
        raw = counts_by_id(trial.map_joint.ROOT/job)
        q = np.array([raw[r["id"]] for r in rows],np.int64)
        base,_ = vision.route(q,frozen["joint"],frozen["match"])
        src,expected = source["rows"][job],old["rows"][job]
        require(src["detector"]["n"]==2784 and src["detector"]["f1"]==expected["det"] and
                all(src[k]["routed"]==1000 for k in trial.VIEWS) and src["weights"]==expected["weights"] and
                trial.change(q)==src["change"] and trial.change(base)==expected["baseline"],
                "Unmatched validation")
        result[job] = dict(weights=expected["weights"],det=expected["det"],baseline=expected["baseline"],
                           modes=compare(q,base,maps,expected))
    return dict(rows=result,segment=old["segment"])


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = plan()
        path,audit = OUT/"plan.json",OUT/"audit.json"
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed protocol")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = dict(plan=checksum(path),**cfg,**score())
        if action=="score" and not audit.exists():
            write(audit,report)
        require(parse(audit)==report and plan()==cfg,"Replay mismatch")
        if action=="check":
            write(OUT/"checked.json",dict(plan=checksum(path),sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
