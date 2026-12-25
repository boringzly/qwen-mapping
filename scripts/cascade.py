"""Joint localization, pixel refinement, background verification and region decoding."""
import json
from pathlib import Path
import sys

from scripts import atlas, balance, detail, rescue, zoom
from scripts.night import atomic, checksum, check_val, parse, require

ROOT = Path("runs/cascade-v1")
WEIGHTS = dict(change_decoder=.08, change_cascade=.12, change_verifier=.08, region_decoder=.05)
PARAMS = dict(change_decoder=29297, change_cascade=29897, change_verifier=16537, region_decoder=44124)
# Keep tiles in all arms. Bits indicate coarse-to-fine, verification, segmentation.
JOBS = {
    "combined": (1, 1, 1), "verified": (1, 1, 0), "coarse_fine": (1, 0, 0),
    "region": (0, 0, 1), "combined77": (1, 1, 1), "region77": (0, 0, 1),
}
LANES = (("combined", "region", "combined77"), ("verified", "coarse_fine", "region77"))
REFS = {"tiles": atlas.ROOT, "hires": detail.ROOT, "tiles77": detail.ROOT,
        "window": rescue.ROOT, "rescue": rescue.ROOT, "rescue77": rescue.ROOT,
        "weak_neg": balance.ROOT, "strong_local": balance.ROOT}
ref, control, LIMITS = detail.ref, detail.control, rescue.LIMITS
PAIRS = tuple((control(k), k) for k in JOBS) + (
    ("coarse_fine", "verified"), ("verified", "combined"), ("region", "combined"),
    ("region77", "combined77"), ("hires", "region"), ("hires", "combined"),
    ("window", "combined"), ("rescue", "combined"), ("rescue77", "combined77"),
    ("weak_neg", "combined"), ("strong_local", "combined"))


def enabled(name):
    return [k for k, flag in zip(WEIGHTS, (1, *JOBS[name]), strict=True) if flag]


def args(name, resume=None):
    cmd = zoom.args(ref(name), resume)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    for key in enabled(name):
        cmd += ["--"+key.replace("_", "-"), str(WEIGHTS[key])]
    return cmd


def expected():
    return dict(parent=zoom.SHA, lanes=[list(lane) for lane in LANES], comparisons=[list(p) for p in PAIRS],
                plans={n:dict(args=args(n), train=zoom.data(ref(n))[1]) for n in JOBS})


def verified(name):
    return atlas.verify_run(name, ROOT, args(name), ref(name), enabled(name), WEIGHTS, PARAMS)


def checks(rows, stats):
    return rescue.checks(rows, stats, jobs=JOBS)


def prepare():
    from qwen_rs.data import datasets
    from qwen_rs.cascade import ChangeCascade, ChangeVerifier, RegionDecoder
    from scripts.atlas_report import read_job
    require(not ROOT.exists(), "Existing cascade run, inspect before resuming")
    for key, cls in zip(list(PARAMS)[1:], (ChangeCascade, ChangeVerifier, RegionDecoder), strict=True):
        require(sum(p.numel() for p in cls().parameters()) == PARAMS[key], "Unexpected size "+key)
    require(sorted(n for lane in LANES for n in lane) == sorted(JOBS) and
            all(ref(a) == ref(b) for a,b in PAIRS), "Invalid comparisons or GPU assignment")
    require(checksum(zoom.PARENT/"rs.safetensors") == zoom.SHA, "Parent mismatch")
    for study in (atlas, detail, rescue, balance):
        require(parse(study.ROOT/"ready.json") == study.expected(), "Changed previous experiment")
        for name, root in REFS.items():
            if root != study.ROOT:
                continue
            row = read_job(name, {}, study=study)
            require(row["state"] == "complete" and all(k in row for k in ("satellite","cd","det")),
                    "Incomplete reference "+name)
            print("Verified", name, row["small_miss"], flush=True)
    for arm in ("fresh", "fresh77"):
        path, digest = zoom.data(arm)
        require(checksum(path/zoom.TRAIN) == digest, "Training rows changed")
        check_val(path, zoom.VALID)
        ds,_,_ = datasets(path, 768, True)
        require(len(ds.items)==14500 and ds.pair_queries(zoom.JOBS[arm][1],4)==3532 and len(ds)==10968,
                "Training budget changed")
        print(arm, len(ds.items), "instructions", len(ds), "units", flush=True)
    ROOT.mkdir()
    atomic(ROOT/"ready.json", json.dumps(expected()))


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:2] == ["lane"]:
        require(parse(ROOT/"ready.json")==expected(), "Plan changed")
        print(*LANES[int(sys.argv[2])])
    else:
        arm, phase = sys.argv[1:]
        atlas.run_matched(arm, phase, sys.modules[__name__], lambda:detail.check_control(control(arm)))
