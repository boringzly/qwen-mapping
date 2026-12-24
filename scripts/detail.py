"""Independent Qwen3-VL-4B continuations on the fixed zoom A/B manifests."""
import json
from pathlib import Path
import sys

from scripts import atlas, zoom
from scripts.night import atomic, checksum, check_val, parse, require
from scripts.refine_report import get_phase

ROOT = Path("runs/detail-v1")
WEIGHTS = dict(change_decoder=.08, prompt_edge=.05, hires_decoder=True, pair_align=True)
PARAMS = dict(change_decoder=29297, prompt_edge=138705, hires_decoder=43592, pair_align=888)
# Keep the previous small-change decoder fixed. Bits are prompt, pyramid, alignment.
JOBS = {
    "fusion": (1,1,1), "prompt": (1,0,0), "hires": (0,1,0), "warp": (0,0,1),
    "spatial": (1,1,0), "temporal": (0,1,1), "tiles77": (0,0,0), "fusion77": (1,1,1),
}
LANES = (("tiles77", "warp", "fusion77", "temporal"), ("fusion", "prompt", "hires", "spatial"))
REFS = {"fresh": zoom.ROOT, "tiles": atlas.ROOT, "joint": atlas.ROOT,
        "fresh77": zoom.ROOT, "joint77": atlas.ROOT}


def ref(name):
    return "fresh77" if name.endswith("77") else "fresh"


def control(name):
    if name == "tiles77":
        return "fresh77"
    return "tiles77" if name.endswith("77") else "tiles"


PAIRS = tuple(dict.fromkeys(
    [(control(n), n) for n in JOBS] + [(ref(n), n) for n in JOBS] +
    [("joint", "fusion"), ("joint77", "fusion77"), ("spatial", "fusion"),
     ("temporal", "fusion"), ("hires", "spatial"), ("hires", "temporal")]))


def enabled(name):
    return [k for k,v in zip(WEIGHTS, (1,*JOBS[name]), strict=True) if v]


def args(name, resume=None):
    cmd = zoom.args(ref(name), resume)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    for key in enabled(name):
        cmd.append("--"+key.replace("_","-"))
        if WEIGHTS[key] is not True:
            cmd.append(str(WEIGHTS[key]))
    return cmd


def expected():
    return dict(parent=zoom.SHA, lanes=[list(lane) for lane in LANES],
                plans={n:dict(args=args(n), train=zoom.data(ref(n))[1]) for n in JOBS})


def verified(name):
    return atlas.verify_run(name, ROOT, args(name), ref(name), enabled(name), WEIGHTS, PARAMS)


def check_control(name):
    root = REFS.get(name, ROOT)
    require((root/f"{name}.state").read_text().strip()=="complete" and
            all((root/f"{name}.{p}.done").is_file() for p in zoom.PHASES), "Incomplete control")
    verify = {atlas.ROOT:atlas.verified, zoom.ROOT:zoom.verified, ROOT:verified}[root]
    record = verify(name)
    require(record==parse(root/name/"checked.json"), "Control changed")
    for p in zoom.PHASES[1:]:
        get_phase({},root,name,p,record["sha256"])


def prepare():
    from qwen_rs.data import datasets
    require(not ROOT.exists(), "Existing run, inspect before resuming")
    require(sorted(n for lane in LANES for n in lane)==sorted(JOBS), "Queue drift")
    require(checksum(zoom.PARENT/"rs.safetensors")==zoom.SHA, "Parent changed")
    for n in REFS:
        check_control(n)
    for k in ("fresh", "fresh77"):
        path, digest = zoom.data(k)
        require(checksum(path/zoom.TRAIN)==digest, "Training manifest mismatch")
        check_val(path,zoom.VALID)
        ds,_,_ = datasets(path,768,True)
        require(len(ds.items)==14500 and ds.pair_queries(zoom.JOBS[k][1],4)==3532
                and len(ds)==10968, "Unexpected number of units")
        print(k, len(ds.items), "instructions", len(ds), "units", flush=True)
    ROOT.mkdir()
    atomic(ROOT/"ready.json", json.dumps(expected()))


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1:2]==["lane"]:
        require(parse(ROOT/"ready.json")==expected(), "Plan changed")
        print(" ".join(LANES[int(sys.argv[2])]))
    else:
        arm,phase = sys.argv[1:]
        atlas.run_matched(arm,phase,sys.modules[__name__],lambda:check_control(control(arm)))
