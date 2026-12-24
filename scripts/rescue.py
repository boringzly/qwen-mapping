"""Matched 4B small-change factorial. All models keep the original tiles decoder."""
import json
from pathlib import Path
import sys

from scripts import atlas, detail, zoom
from scripts.night import atomic, checksum, check_val, parse, require

ROOT = Path("runs/rescue-v1")
WEIGHTS = dict(change_decoder=.08, change_proposal=.12, local_mask=.12, hard_negative=.035)
PARAMS = dict(change_decoder=29297, change_proposal=21793, local_mask=0, hard_negative=0)
# A forms a full 2^3 design with the existing tiles control. B repeats the joint arm.
JOBS = {
    "rescue": (1,1,1), "proposal": (1,0,0), "window": (0,1,0), "mining": (0,0,1),
    "proposal_window": (1,1,0), "proposal_mining": (1,0,1), "window_mining": (0,1,1),
    "rescue77": (1,1,1),
}
LANES = (("proposal", "mining", "proposal_mining", "rescue77"),
         ("rescue", "window", "proposal_window", "window_mining"))
REFS = {"tiles": atlas.ROOT, "tiles77": detail.ROOT}
ref, control = detail.ref, detail.control
PAIRS = tuple((control(k), k) for k in JOBS) + (
    ("proposal_window","rescue"), ("proposal_mining","rescue"), ("window_mining","rescue"))


def enabled(name):
    return [k for k, v in zip(WEIGHTS, (1,*JOBS[name]), strict=True) if v]


def args(name, resume=None):
    cmd = zoom.args(ref(name), resume)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    for key in enabled(name):
        cmd += ["--"+key.replace("_","-"), str(WEIGHTS[key])]
    return cmd


def expected():
    return dict(parent=zoom.SHA, lanes=[list(lane) for lane in LANES],
                plans={n:dict(args=args(n), train=zoom.data(ref(n))[1]) for n in JOBS})


def verified(name):
    return atlas.verify_run(name, ROOT, args(name), ref(name), enabled(name), WEIGHTS, PARAMS)


# Fixed before training. Compare integer counts, never rounded dashboard percentages.
LIMITS = ("any_empty", "medium_empty", "large_empty", "empty_fp", "small_fp", "fp")
BASELINE = (2785, 1749, 617, 12089723, 19290706, 97883073)


def checks(rows, stats, jobs=JOBS):
    require(rows["tiles"]["small_miss"] == 875 and
            tuple(stats["tiles"][k] for k in LIMITS) == BASELINE, "Changed A control")
    out = {}
    for name in jobs:
        if name not in stats:
            continue
        base = control(name)
        diff = {k:stats[name][k]-stats[base][k] for k in LIMITS}
        miss = rows[name]["small_miss"] - rows[base]["small_miss"]
        more = [k for k,v in diff.items() if v > 0]
        label = "漏检未降" if miss >= 0 else "误报增加" if more else "达标"
        if base == "tiles77":
            label = "B 批复验 · " + ("同向改善" if label == "达标" else label)
        out[name] = dict(base=base, miss=miss, diff=diff, increased=more, label=label,
                         passed=(base=="tiles" and miss < 0 and not more))
    return out


def prepare():
    from qwen_rs.data import datasets
    from qwen_rs.proposals import ChangeProposal
    require(not ROOT.exists(), "Inspect existing run before resuming")
    require(sum(p.numel() for p in ChangeProposal().parameters()) == PARAMS["change_proposal"],
            "Wrong proposal size")
    require(sorted(n for lane in LANES for n in lane)==sorted(JOBS), "Queue drift")
    require(checksum(zoom.PARENT/"rs.safetensors")==zoom.SHA, "Parent changed")
    for name in REFS:
        detail.check_control(name)
        base = ref(name)
        path, digest = zoom.data(base)
        require(checksum(path/zoom.TRAIN)==digest, "Training manifest mismatch")
        check_val(path, zoom.VALID)
        ds,_,_ = datasets(path,768,True)
        require(len(ds.items)==14500 and ds.pair_queries(zoom.JOBS[base][1],4)==3532
                and len(ds)==10968, "Unexpected training budget")
        print(name, len(ds.items), "instructions", len(ds), "units", flush=True)
    ROOT.mkdir()
    atomic(ROOT/"ready.json", json.dumps(expected()))


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1:2]==["lane"]:
        require(parse(ROOT/"ready.json")==expected(), "Plan changed")
        print(" ".join(LANES[int(sys.argv[2])]))
    else:
        arm, phase = sys.argv[1:]
        atlas.run_matched(arm,phase,sys.modules[__name__],lambda:detail.check_control(control(arm)))
