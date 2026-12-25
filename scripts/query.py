"""Matched 4B direct mask queries, semantic exchange and flow matching."""
import json
from pathlib import Path
import sys

from scripts import atlas, balance, cascade, detail, rescue, zoom
from scripts.night import atomic, checksum, check_val, parse, require

ROOT = Path("runs/query-v1")
WEIGHTS = dict(change_decoder=.08, query_decoder=.25, semantic_bridge=.2, mask_flow=.15)
PARAMS = dict(change_decoder=29297, query_decoder=1358364, semantic_bridge=131803, mask_flow=66096)
# Query decoder in all runs. Isolate dense semantic supervision and flow in a 2x2 design.
JOBS = {"transport":(1,1), "semantic":(1,0), "direct":(0,0), "flow":(0,1),
        "transport77":(1,1), "semantic77":(1,0)}
LANES = (("transport","direct","transport77"), ("semantic","flow","semantic77"))
REFS = {"tiles":atlas.ROOT, "tiles77":detail.ROOT, "hires":detail.ROOT,
        "window":rescue.ROOT, "weak_neg":balance.ROOT, "strong_local":balance.ROOT,
        "combined":cascade.ROOT, "combined77":cascade.ROOT}
ref, control, LIMITS = detail.ref, detail.control, rescue.LIMITS
PAIRS = tuple((control(k),k) for k in JOBS) + (
    ("direct","semantic"),("direct","flow"),("flow","transport"),
    ("semantic","transport"),("semantic77","transport77"),
    ("combined","transport"),("combined","semantic"),("combined77","transport77"),
    ("combined77","semantic77"),("hires","semantic"),("hires","transport"),
    ("window","transport"),("weak_neg","transport"),("strong_local","transport"))


def enabled(name):
    return [k for k,flag in zip(WEIGHTS,(1,1,*JOBS[name]),strict=True) if flag]


def args(name,resume=None):
    cmd = zoom.args(ref(name),resume)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    for key in enabled(name):
        cmd += ["--"+key.replace("_","-"),str(WEIGHTS[key])]
    return cmd


def expected():
    return dict(parent=zoom.SHA, lanes=[list(x) for x in LANES], comparisons=[list(p) for p in PAIRS],
                plans={n:dict(args=args(n),train=zoom.data(ref(n))[1]) for n in JOBS})


def verified(name):
    return atlas.verify_run(name,ROOT,args(name),ref(name),enabled(name),WEIGHTS,PARAMS)


def checks(rows,stats):
    return rescue.checks(rows,stats,jobs=JOBS)


def prepare():
    from qwen_rs.data import datasets
    from qwen_rs.query import MaskFlow, QueryDecoder, SemanticBridge
    require(not ROOT.exists(), "Existing query experiments, inspect before resuming")
    require(parse(cascade.ROOT/"ready.json")==cascade.expected(), "Previous plan changed")
    require(checksum(zoom.PARENT/"rs.safetensors")==zoom.SHA, "Wrong parent checkpoint")
    require(sorted(n for lane in LANES for n in lane)==sorted(JOBS)
            and all(ref(a)==ref(b) for a,b in PAIRS), "Invalid schedule")
    spec = parse(zoom.PARENT/"rs.json")["spec"]
    width = spec["visual_width"]
    modules = (QueryDecoder(width,spec["text_width"]), SemanticBridge(width*2), MaskFlow())
    for k,net in zip(list(PARAMS)[1:],modules,strict=True):
        require(sum(p.numel() for p in net.parameters()) == PARAMS[k], "Unexpected branch size "+k)
    for name in ("tiles","tiles77"):
        detail.check_control(name)
        arm = ref(name)
        path,digest = zoom.data(arm)
        require(checksum(path/zoom.TRAIN)==digest, "Training data changed")
        check_val(path,zoom.VALID)
        ds,_,_=datasets(path,768,True)
        require(len(ds.items)==14500 and ds.pair_queries(zoom.JOBS[arm][1],4)==3532 and
                len(ds)==10968 and ds.enable_land()==3400, "Different training budget")
        print(arm, len(ds), "units including 3400 land masks",flush=True)
    ROOT.mkdir()
    atomic(ROOT/"ready.json", json.dumps(expected()))


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1:2]==["lane"]:
        require(parse(ROOT/"ready.json")==expected(), "Plan changed")
        print(*LANES[int(sys.argv[2])])
    else:
        arm,phase=sys.argv[1:]
        atlas.run_matched(arm,phase,sys.modules[__name__],lambda:detail.check_control(control(arm)))
