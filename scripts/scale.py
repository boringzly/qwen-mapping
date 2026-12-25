"""A stepwise data, spatial weighting, learning rate and architecture comparison."""
from pathlib import Path
import json
import sys

from scripts import atlas, detail, query, rescue, zoom
from scripts.night import atomic, check_val, checksum, parse, require, train_run, evaluate
from scripts.scale_data import DATA, TRAIN

ROOT = Path("runs/scale-v1")
DIGEST = "1c710786b5b3ae3d28af8e5177eea81574d0da8c478d685537b1fa067ca6a02c"
UNITS, PAIRS_TRAIN, LAND, STEPS = 27168,9832,9700,6792
# Balance by data source, raise shared and visual LR, use query plus dense bridge.
JOBS = {"adapt":(0,1,0),"adapt_query":(0,1,1),"expanded":(1,0,0),"uniform":(0,0,0)}
LANES = (("adapt","expanded"),("adapt_query","uniform"))
REFS = {"tiles":atlas.ROOT, "hires":detail.ROOT, "semantic":query.ROOT, "transport":query.ROOT}
PAIRS = tuple(("tiles",name) for name in JOBS) + (
    ("expanded","uniform"), ("uniform","adapt"), ("adapt","adapt_query"),
    ("semantic","adapt_query"), ("transport","adapt_query"),
    ("hires","adapt"), ("hires","adapt_query"))
WEIGHTS, PARAMS, LIMITS = query.WEIGHTS, query.PARAMS, rescue.LIMITS


def enabled(name):
    return query.enabled("semantic") if JOBS[name][2] else ["change_decoder"]


def args(name,resume=None):
    balance,adapt,bridge = JOBS[name]
    cmd = query.args("semantic",resume) if bridge else atlas.args("tiles",resume)
    for key,value in (("--out",ROOT/name),("--data",DATA),("--save-steps",500)):
        cmd[cmd.index(key)+1] = str(value)
    if not balance:
        cmd.remove("--balance-sources")
    if adapt:
        cmd[cmd.index("--lr")+1] = "5e-5"
        cmd[cmd.index("--vision-lr")+1] = "1.5e-6"
    return cmd


def expected():
    return dict(parent=zoom.SHA, train=DIGEST, units=UNITS, steps=STEPS,
                lanes=[list(x) for x in LANES], comparisons=[list(p) for p in PAIRS],
                plans={n:args(n) for n in JOBS})


def checks(rows,stats):
    return rescue.checks(rows,stats,jobs=JOBS)


def verified(name):
    command = args(name)
    override = dict(balance_sources=bool(JOBS[name][0]),lr=float(command[command.index("--lr")+1]),
                    vision_lr=float(command[command.index("--vision-lr")+1]))
    return atlas.verify_run(name,ROOT,command,"fresh",enabled(name),WEIGHTS,PARAMS,
                            digest_train=DIGEST,steps=STEPS,units=UNITS,pairs=PAIRS_TRAIN,
                            land=LAND,overrides=override)


def validate():
    require(parse(DATA/"verified.json")==dict(digest=DIGEST,pairs=PAIRS_TRAIN,units=UNITS) and
            checksum(DATA/TRAIN)==DIGEST and checksum(zoom.PARENT/"rs.safetensors")==zoom.SHA,
            "Training data or parent changed")
    check_val(DATA,zoom.VALID)


def prepare():
    from qwen_rs.data import datasets
    require(not ROOT.exists() and parse(query.ROOT/"ready.json")==query.expected(),"Check queue before starting")
    require(sorted(n for lane in LANES for n in lane)==sorted(JOBS),"Changed lanes")
    validate()
    detail.check_control("tiles")
    ds,_,_ = datasets(DATA,768,True)
    require(len(ds.items)==37000 and ds.pair_queries(42,4)==PAIRS_TRAIN and len(ds)==UNITS==4*STEPS
            and ds.enable_land()==LAND,"Inconsistent training budget")
    ROOT.mkdir()
    atomic(ROOT/"ready.json",json.dumps(expected()))
    print("Ready",len(ds),"units",STEPS,"updates per run",flush=True)


def run(name,phase):
    import torch
    torch.set_num_threads(2)
    require(name in JOBS and phase in zoom.PHASES and torch.cuda.device_count()==1,"Expected one GPU")
    folder = ROOT/name
    if phase=="train":
        validate()
        train_run(folder,DIGEST,lambda resume:args(name,resume),init_hash=zoom.SHA,timeout=28800)
        record = verified(name)
        atomic(folder/"checked.json",json.dumps(record))
        print(name,record,flush=True)
        return
    record = verified(name)
    require(parse(folder/"checked.json")==record,"Weights changed")
    if phase=="segment":
        from scripts.extension_eval import run as segment
        segment(name,base=folder,results_root=ROOT,digest=record["sha256"],probe_masks=True)
    else:
        evaluate(name,phase,root=ROOT,diagnostics=True,probe_masks=phase=="change")


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    else:
        require(parse(ROOT/"ready.json")==expected(),"Plan changed")
        if sys.argv[1:2]==["lane"]:
            print(*LANES[int(sys.argv[2])])
        else:
            run(*sys.argv[1:])
