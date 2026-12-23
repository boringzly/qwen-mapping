"""Matched 4B continuations and validation. All arms train a single joint checkpoint."""
import json
from pathlib import Path
import sys

from scripts import coverage
from scripts.night import atomic, checksum, check_val, evaluate, parse, require, train_run
from scripts.refine import TRAIN, VALID

ROOT = Path("runs/zoom-v1")
PARENT = coverage.ROOT/"local"/"final"
SHA = "47309bfa0159df2685e8ba890dfd29a8b6b60dba323bc92faadb2b2fb13603ca"
STEPS = coverage.STEPS
PHASES = ("train", "segment", "change", "legacy")
# Data, seed, land crop, change crop, empty-pair penalty.
JOBS = {
    "control77": ("original",77,False,False,False),
    "local77": ("original",77,False,False,False),
    "replay": ("original",42,False,False,False),
    "fresh": ("a",42,False,False,False),
    "land": ("a",42,True,False,False),
    "change": ("a",42,False,True,False),
    "both": ("a",42,True,True,False),
    "guard": ("a",42,False,False,True),
    "combined": ("a",42,True,True,True),
    "guardcd": ("a",42,False,True,True),
    "fresh77": ("b",77,False,False,False),
    "combined77": ("b",77,True,True,True),
}
PAIRS = (("control77","local77"), ("replay","fresh"), ("fresh","land"), ("fresh","change"),
         ("land","both"), ("change","both"), ("fresh","guard"), ("both","combined"),
         ("guard","guardcd"), ("guardcd","combined"), ("fresh","combined"), ("fresh77","combined77"))


def parent(name):
    return (coverage.INIT,coverage.SHA) if name in ("control77","local77") else (PARENT,SHA)


def data(name):
    tag = JOBS[name][0]
    if tag == "original":
        return coverage.DATA,coverage.DIGEST
    from scripts.zoom_data import DIGESTS, DEST
    return DEST/tag,DIGESTS[tag]


def args(name, resume=None):
    _, seed, land, change, guard = JOBS[name]
    cmd = coverage.args("control" if name=="control77" else "local",resume)
    if not resume:
        cmd[cmd.index("--init-from")+1] = str(parent(name)[0])
    for key, value in (("out",ROOT/name),("data",data(name)[0]),("seed",seed)):
        cmd[cmd.index("--"+key)+1] = str(value)
    if land:
        cmd.append("--zoom-land")
    if change:
        cmd.append("--zoom-change")
    if guard:
        cmd += ["--empty-guard", "0.04"]
    return cmd


def verified(name):
    import torch
    from safetensors.torch import load_file
    base,sha = parent(name)
    _,seed,land,change,guard = JOBS[name]
    path = ROOT/name
    cmd = args(name)
    require(parse(ROOT/(name+".plan.json")) == dict(args=cmd,init=sha,train=data(name)[1]),"Plan changed")
    last = path/f"checkpoint-{STEPS}"
    state = parse(last/"trainer_state.json")
    digest = checksum(path/"final/rs.safetensors")
    require(state["global_step"]==state["max_steps"]==STEPS and state["epoch"]==1
            and digest==checksum(last/"rs.safetensors"), "Unfinished run")
    meta = parse(path/"final/rs.json")
    ref = parse(base/"rs.json")
    require(all(meta[k]==ref[k] for k in ("model","spec","tasks","size","pos_weights","pair_weight"))
            and dict({"mask_refine":False},**meta["tuning"])==dict({"mask_refine":False},**ref["tuning"])
            and meta["seed"]==seed and meta["nir_mode"]=="rgb" and not meta["smoke"]
            and meta["train_units"]==10968 and meta["pairs"]==3532 and meta["land_d4"] and meta["date_jitter"]
            and meta.get("zoom_land",False)==land and meta.get("zoom_change",False)==change, "Model drift")
    for key in ("lr","vision_lr","native_lr","land_contour","land_exclusion","change_tversky",
                "tile_overlap","empty_guard","change_rescue","change_guard","land_sides"):
        flag = "--"+key.replace("_","-")
        require(meta.get(key,0.)==(float(cmd[cmd.index(flag)+1]) if flag in cmd else 0.), "Setting drift: "+key)
    tensors = load_file(str(path/"final/rs.safetensors"))
    require(all(torch.isfinite(t).all().item() for t in tensors.values()), "Nonfinite weights")
    return dict(sha256=digest,parameters=sum(t.numel() for t in tensors.values()))


def run(name, phase):
    import torch
    torch.set_num_threads(2)
    require(torch.cuda.device_count()==1 and name in JOBS and phase in PHASES, "Expected one GPU and known job")
    folder = ROOT/name
    if phase=="train":
        base,sha = parent(name)
        source,digest = data(name)
        require(checksum(base/"rs.safetensors")==sha and checksum(source/TRAIN)==digest,"Source changed")
        check_val(source,VALID)
        train_run(folder,digest,lambda resume:args(name,resume),init_hash=sha)
        record = verified(name)
        atomic(folder/"checked.json",json.dumps(record))
        print(name,record,flush=True)
        return
    record = verified(name)
    require(parse(folder/"checked.json")==record,"Unverified checkpoint")
    if phase=="segment":
        from scripts.extension_eval import run as segment
        segment(name,base=folder,results_root=ROOT,digest=record["sha256"],probe_masks=True)
    else:
        evaluate(name,phase,root=ROOT,diagnostics=True,probe_masks=phase=="change")


if __name__=="__main__":
    run(*sys.argv[1:])
