"""Paired continuations from two verified 4B checkpoints. Each row starts independently."""
import json
from pathlib import Path
import sys

from scripts.extension_experiment import arguments, TRAIN, VALID
from scripts.night import atomic, checksum, parse, require, check_val, train_run, evaluate
from scripts.weekend import ROOT as PREVIOUS

ROOT = Path("runs/refine-v1")
DATA = Path("/data/seg-1218-v1/refine-v1")
DIGEST = "13433e1d5e21e326cefd9e8708bce93e0bf7e614d95c0f67950698ceda62a197"
PARENTS = {
    "joint4": "d32ba9c7cf09a167bf57fd8f2893ac2d4adfd509c900626e422d26f5b7229532",
    "small4": "23683a3750f0651996b0626a5518d7a4cb0ef2e90a7d2ec004959c4835ceaf55",
}
COMMON = ["--land-d4","--date-jitter","--land-exclusion",".25","--land-contour",".15",
          "--change-tversky",".25"]
BALANCE = ["--seg-focus",".08","--change-rescue",".08","--change-guard",".015"]
ARMS = {"control": [], "refined": BALANCE+["--mask-refine"], "loss": BALANCE}
ARMS["sides"] = ARMS["refined"]+["--land-sides",".3"]
PILOT = 160
STEPS = 2767


def spec(name):
    parent,arm = name.split("-")
    short = arm.startswith("pilot_")
    arm = arm.removeprefix("pilot_")
    require(parent in PARENTS and arm in ARMS, "Unknown experiment")
    return parent,arm,PILOT if short else STEPS


def args(name, resume=None):
    parent,arm,n = spec(name)
    cmd = arguments("B",resume)
    changes = {"--data": DATA,"--out": ROOT/name,"--lr":"1e-5","--vision-lr":"3e-7",
               "--native-lr":".0002","--save-steps":min(n,250),"--seed":42}
    if not resume:
        changes["--init-from"] = PREVIOUS/parent/"final"
    for key,value in changes.items():
        cmd[cmd.index(key)+1] = str(value)
    return cmd + COMMON + ARMS[arm] + (["--max-steps",str(n)] if n==PILOT else [])


def verify(name):
    import torch
    from safetensors.torch import load_file
    parent,arm,n = spec(name)
    dest = ROOT/name
    last = dest/f"checkpoint-{n}"
    state = parse(last/"trainer_state.json")
    cmd = args(name)
    require(parse(dest.with_suffix(".plan.json"))==dict(args=cmd,train=DIGEST,init=PARENTS[parent]),"Plan drift")
    sha = checksum(dest/"final/rs.safetensors")
    require(state["global_step"]==state["max_steps"]==n and (n==PILOT or state["epoch"]==1)
            and sha==checksum(last/"rs.safetensors"),"Unfinished training")
    meta = parse(dest/"final/rs.json")
    ref = parse(PREVIOUS/parent/"final/rs.json")
    tune = dict(ref["tuning"],mask_refine="--mask-refine" in cmd)
    require(dict({"mask_refine":False},**meta["tuning"])==tune and meta["nir_mode"]=="rgb" and
            meta["train_units"]==11068 and meta["pairs"]==3532 and meta["seed"]==42 and
            all(meta[k]==ref[k] for k in ("size","model","tasks","spec","smoke","pos_weights","pair_weight")),
            "Changed training setup")
    for key in ("lr","vision_lr","native_lr","land_contour","land_exclusion","change_tversky",
                "seg_focus","change_rescue","change_guard","land_sides"):
        flag = "--"+key.replace("_","-")
        require(meta.get(key,0.)==(float(cmd[cmd.index(flag)+1]) if flag in cmd else 0.),"Drift: "+key)
    require(meta["land_d4"] and meta["date_jitter"],"Missing augmentation")
    tensors = load_file(str(dest/"final/rs.safetensors"))
    require(all(torch.isfinite(p).all().item() for p in tensors.values()),"Nonfinite parameters")
    if tune["mask_refine"]:
        for task in ("segment","change"):
            require(bool(torch.count_nonzero(tensors[f"mask_refine.delta.{task}.weight"])),"Inactive branch")
    return dict(sha256=sha,parameters=sum(p.numel() for p in tensors.values()))


def run(name,phase):
    if (ROOT/"pause-full").exists() and phase=="train" and spec(name)[2]==STEPS:
        # Some older shell runners are already running. Never let them fall through to evaluation.
        atomic(ROOT/(name+".paused"),"before train\n")
        print("Planned stop before full training",name,flush=True)
        raise SystemExit(75)
    import torch
    torch.set_num_threads(2)
    require(torch.cuda.device_count()==1,"Use one isolated GPU")
    ROOT.mkdir(exist_ok=True)
    if phase=="panel" and name in PARENTS:
        from scripts.refine_panel import measure
        return measure(name,PREVIOUS/name,PARENTS[name])
    parent,arm,n = spec(name)
    folder = ROOT/name
    if phase=="train":
        require(checksum(DATA/TRAIN)==DIGEST,"Changed training manifest")
        check_val(DATA,VALID)
        require(checksum(PREVIOUS/parent/"final/rs.safetensors")==PARENTS[parent],"Parent drift")
        train_run(folder,DIGEST,lambda resume: args(name,resume),init_hash=PARENTS[parent])
        record = verify(name)
        atomic(folder/"checked.json",json.dumps(record))
        print(name,record,flush=True)
        return
    record = verify(name)
    require(parse(folder/"checked.json")==record,"Unverified checkpoint")
    if n==PILOT and phase=="panel":
        from scripts.refine_panel import measure
        measure(name,folder,record["sha256"])
    elif n==STEPS and phase=="segment":
        from scripts.extension_eval import run as segment
        segment(name,base=folder,results_root=ROOT,digest=record["sha256"])
    elif n==STEPS and phase in ("change","legacy"):
        evaluate(name,phase,root=ROOT,diagnostics=True)
    else:
        raise ValueError(phase)


if __name__=="__main__":
    run(*sys.argv[1:])
