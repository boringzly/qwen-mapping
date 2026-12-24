"""Bounded follow-up to rescue. Keep A fixed and vary a single loss coefficient."""
from datetime import datetime
import json
from pathlib import Path
import sys

from scripts import atlas, detail, rescue, zoom
from scripts.night import atomic, checksum, check_val, parse, require

ROOT = Path("runs/balance-v1")
CUTOFF = "2026-12-25T08:00:00+08:00"
JOBS = {"weak_neg": ("hard_negative", .015), "strong_neg": ("hard_negative", .07),
        "strong_local": ("local_mask", .24), "weak_local": ("local_mask", .06)}
LANES = (("strong_neg", "weak_local"), ("weak_neg", "strong_local"))
PARAMS = rescue.PARAMS
ref = rescue.ref


def scales(name):
    key, weight = JOBS[name]
    return {**rescue.WEIGHTS, key:weight}


def enabled(name):
    return list(scales(name))


def args(name, resume=None):
    cmd = rescue.args("rescue", resume)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    key, value = JOBS[name]
    cmd[cmd.index("--"+key.replace("_","-"))+1] = str(value)
    return cmd


def expected():
    return dict(parent=zoom.SHA, lanes=[list(lane) for lane in LANES], cutoff=CUTOFF,
                plans={n:dict(args=args(n),train=zoom.data("fresh")[1]) for n in JOBS})


def verified(name):
    return atlas.verify_run(name, ROOT, args(name), "fresh", enabled(name), scales(name), PARAMS)


def validate():
    require(parse(rescue.ROOT/"ready.json")==rescue.expected(), "Rescue plan changed")
    require(parse(detail.ROOT/"ready.json")==detail.expected(), "Detail plan changed")
    priority = (rescue.ROOT/"priority.plan").read_text().splitlines()
    require(priority == [" ".join((d[-2],*r,d[-1])) for d,r in zip(detail.LANES,rescue.LANES)],
            "Unexpected previous order")


def prepare():
    from qwen_rs.data import datasets
    require(not ROOT.exists(), "Existing follow-up. Inspect first.")
    validate()
    require(sorted(n for lane in LANES for n in lane)==sorted(JOBS), "Unexpected assignment")
    detail.check_control("tiles")
    source, digest = zoom.data("fresh")
    require(checksum(zoom.PARENT/"rs.safetensors")==zoom.SHA and checksum(source/zoom.TRAIN)==digest,
            "Wrong source or parent")
    check_val(source,zoom.VALID)
    ds,_,_ = datasets(source,768,True)
    require(len(ds.items)==14500 and ds.pair_queries(42,4)==3532 and len(ds)==10968, "Budget mismatch")
    ROOT.mkdir()
    atomic(ROOT/"ready.json",json.dumps(expected()))
    print("Verified tiles, parent, fixed A, manifests, previous order and cutoff", CUTOFF)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1:2]==["lane"]:
        validate()
        require(parse(ROOT/"ready.json")==expected(), "Plan changed")
        print(int(datetime.fromisoformat(CUTOFF).timestamp()), *LANES[int(sys.argv[2])])
    else:
        name, phase = sys.argv[1:]
        atlas.run_matched(name,phase,sys.modules[__name__],lambda:detail.check_control("tiles"))
