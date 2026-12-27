"""Audit the two high-LR dual-supervision checkpoints with frozen temporal predictions."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.auto_experts import TEMPORAL, decide
from qwen_rs.nonempty_change import MODES, decisions
from scripts import temporal_audit as temporal, transfer_audit as trial, vision_routes as routes
from scripts.transfer_controls import localization
from scripts.map_data import CD_SHA, SAT_SHA, DIGEST, ROOT, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id

OUT = ROOT/"nonempty-change"
PARENT = routes.OUT/"visual_kd"
SOURCE = "fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59"
JOBS = ("p_visual_kd","q_visual_kd")


def plan():
    routes.guard(OUT)
    routes.guard(PARENT)
    cfg = routes.plan("visual_kd")
    require(parse(PARENT/"plan.json")==cfg and checksum(PARENT/"audit.json")==SOURCE and
            parse(PARENT/"checked.json")==dict(sha=SOURCE,plan=checksum(PARENT/"plan.json")),
            "Different reference")
    code = ("scripts/nonempty_change.py", "qwen_rs/nonempty_change.py", "qwen_rs/temporal_review.py",
            "qwen_rs/temporal_selection.py", "qwen_rs/change_agreement.py", "qwen_rs/auto_experts.py")
    return dict(train=DIGEST, val=CD_SHA, sat=SAT_SHA, reference=SOURCE, modes=list(MODES),
                sources={k:cfg["sources"][k] for k in JOBS}, code={f:checksum(Path(f)) for f in code},
                n=22248, seed=42, repeats=2000, threshold=.5, small=.01,
                primary="p_visual_kd joint_check vs compact")


def partitions(q, baseline, original):
    """Describe the baseline decisions only after they have been made."""
    pos,n = q[:,3:].T
    small = (pos>0)&(100*pos<=n)
    high = q[:,:2].sum(1) > n//100
    clear = baseline[:,:2].sum(1)==0
    replace = original!=0
    groups = dict(keep=~replace, small_clear=replace & ~high & clear, large_clear=replace & high & clear,
                  small_swap=replace & ~high & ~clear, large_swap=replace & high & ~clear)
    require(np.all(np.stack(list(groups.values())).sum(0)==1), "Overlapping actions")
    result = {}
    for k,idx in groups.items():
        s = small & idx
        before,after = q[:,0]>0,baseline[:,0]>0
        result[k] = dict(n=int(idx.sum()), small=int(s.sum()), lost=int((s & before & ~after).sum()),
                         gained=int((s & ~before & after).sum()), empty=int((idx & (pos==0)).sum()))
    return result


def compare(q,j,m,record):
    compact,routes_used = routes.route(q,j,m)
    require(trial.change(compact)==record["change"] and routes_used==record["routes"], "Reference drift")
    # The choice functions receive only three predicted sizes and image size.
    area = [v[:,:2].sum(1) for v in (q,j,m)]
    branches = decisions(*area,q[:,4])
    predictions = np.stack([q,j,m],1)
    chosen = {k:predictions[np.arange(len(q)),v] for k,v in branches.items()}
    require(np.array_equal(compact,chosen["compact"]), "Baseline selection mismatch")
    actions = partitions(q,compact,branches["compact"])
    transition = record["vs_qwen"]["transition"]
    require(sum(a["small"] for a in actions.values())==3964 and
            sum(a["lost"] for a in actions.values())==transition["loss"][0] and
            sum(a["gained"] for a in actions.values())==transition["gain"][0], "Lost cases mismatch")
    eligible = (area[0]<=q[:,4]//100)&(area[1]>0)&(area[1]<area[0])
    require(actions["small_swap"]["n"]==int(eligible.sum()), "Replacement mismatch")
    modes = {}
    for k,z in chosen.items():
        routes.guard(OUT)
        changed = branches[k]!=branches["compact"]
        require(not np.any(changed & ~eligible) and
                np.array_equal(z[:,:2].sum(1)==0,compact[:,:2].sum(1)==0), "Other gate changed")
        summary = trial.change(z)
        require(summary["any_empty"]==record["change"]["any_empty"] and
                summary["blank"]==record["change"]["blank"], "Different empty decisions")
        effect = trial.paired_change(compact,z)
        loc = localization(compact,z)
        require(effect["empty"]["added"]==effect["empty"]["removed"]==0 and
                loc["gained_half"]-loc["lost_half"]==summary["areas"]["small"]["half"]-
                record["change"]["areas"]["small"]["half"], "Transition mismatch")
        modes[k] = dict(change=summary, switched=int(changed.sum()), vs_compact=effect,
                        vs_qwen=trial.paired_change(q,z), localization=loc,
                        routes=np.bincount(branches[k],minlength=3).tolist())
    require(modes["compact"]["vs_qwen"]==record["vs_qwen"] and
            modes["keep"]["switched"]==actions["small_swap"]["n"], "Wrong controls")
    return dict(weights=record["weights"],det=record["det"],actions=actions,modes=modes)


def evaluate(cfg):
    report = parse(PARENT/"audit.json")
    segment,_ = routes.compact.original.original.dispatched_land()
    rows = temporal.panel()
    require(segment==report["segment"] and segment["wordings"]==2 and
            decide("detect","",())[0]=="boxes" and
            all(decide("change",r["instruction"],[r["size"][::-1]]*2)[0]==TEMPORAL for r in rows),
            "Wrong segmentation, detection or change dispatch")
    src = temporal.read_pairs(rows,{k:temporal.SOURCE[k] for k in ("inference","validation")})
    result = {}
    for job in JOBS:
        f = trial.OUT/(job+".json")
        record = trial.verify(job)
        require(checksum(f)==cfg["sources"][job] and record==parse(f), "Wrong checkpoint audit")
        base,prior = record["rows"][job],report["rows"][job]
        require(base["weights"]==prior["weights"] and base["detector"]["f1"]==prior["det"]
                and base["detector"]["n"]==2784 and all(base[v]["routed"]==1000 for v in trial.VIEWS),
                "Different 4B or detection regression")
        saved = counts_by_id(trial.map_joint.ROOT/job)
        q = np.array([saved[r["id"]] for r in rows],np.int64)
        require(trial.change(q)==base["change"], "Wrong Qwen counts")
        result[job] = compare(q,src["joint"],src["match"],prior)
        print("Replayed",job,flush=True)
    return dict(plan=checksum(OUT/"plan.json"),rows=result,segment=segment,**cfg)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare", "score", "check"), "CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path, audit = OUT/"plan.json", OUT/"audit.json"
        cfg = plan()
        if action == "prepare" and not path.exists():
            write(path, cfg)
        require(parse(path) == cfg, "Plan changed")
        print("Plan", checksum(path), flush=True)
        if action == "prepare":
            return
        report = evaluate(cfg)
        if action == "score" and not audit.exists():
            write(audit, report)
        require(report == parse(audit) and cfg == plan(), "Replay mismatch")
        if action == "check":
            write(OUT/"checked.json", dict(sha=checksum(audit), plan=report["plan"]))
        print(action, checksum(audit), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
