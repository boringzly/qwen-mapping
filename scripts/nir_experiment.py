"""4B NIR study on the frozen diverse curriculum. Never use the validation index in training."""
from pathlib import Path
import json
import sys

from scripts.land_experiment import ROOT as PRIOR, PARENT, LAND, PAIRS, UNITS, DIGESTS, TRAIN, VALID
from scripts.land_experiment import arguments as previous, plan as previous_plan
from scripts.night import atomic, checksum, parse, require, train_run, check_val
from scripts.nir_data import DATA, ROOT as BANDS

ROOT = Path("runs/nir-v1")
BASE = "2f124376d18d3487e58c90cf8191028246e97a0aa306c10a803d9546ac14c1f6"
RGB = "fa1973c4130b6a08dce5d6eb84779890fd0f34383dadc3eebcb1be85d9ca6eb6"
TRAIN_NIR = "8ebdc4d2272616465c101f25e32dc13dae8c0e695c8bad781dac1fcede5df496"
VAL_NIR = "3d32ce2ffe3fa57fbeb3dcb633cff64e09f65c84dcf45a49479ecbb6bfd8f052"
MODES = {"rgb": ("rgb", 42), "fusion": ("fusion", 42), "dropout": ("dropout", 42),
         "dual": ("dual", 42), "distill": ("distill", 42), "rgb77": ("rgb", 77), "distill77": ("distill", 77)}


def folder(name):
    require(name in MODES, "Unknown arm")
    return PRIOR/"diverse" if name == "rgb" else ROOT/name


def arguments(name, resume=None):
    mode, seed = MODES[name]
    args = previous("diverse", resume)
    args[args.index("--out")+1] = str(folder(name))
    args[args.index("--seed")+1] = str(seed)
    if mode != "rgb":
        args.extend(["--nir-mode", mode, "--nir-index", str(BANDS/"train.json")])
    return args


def plan(name):
    return dict(args=arguments(name), init=BASE, train=DIGESTS["diverse"])


def verify(name):
    require(checksum(PARENT/"final/rs.safetensors") == BASE == parse(PARENT/"checked.json")["sha256"],
            "Parent changed")
    require(plan("rgb") == previous_plan("diverse") == parse(PRIOR/"diverse.plan.json"), "Unmatched reference")
    require(checksum(DATA/TRAIN) == DIGESTS["diverse"] and DATA == LAND/"diverse", "Different instructions")
    check_val(DATA, VALID)
    if MODES[name][0] != "rgb":
        require(checksum(BANDS/"train.json") == TRAIN_NIR, "Training NIR changed")


def validate(name):
    import torch
    from safetensors.torch import load_file
    from qwen_rs.native import SpectralFusion
    path = folder(name)
    mode, seed = MODES[name]
    require(parse(path.with_suffix(".plan.json")) == plan(name), "Changed plan")
    metadata = parse(path/"final/rs.json")
    base = parse(folder("rgb")/"final/rs.json")
    original = dict(base["tuning"], spectral=mode != "rgb")
    require(dict(metadata["tuning"], **({} if "spectral" in metadata["tuning"] else {"spectral": False})) == original,
            "Backbone or decoder changed")
    for k in ("model", "spec", "tasks", "smoke", "lr", "vision_lr", "native_lr", "size", "pos_weights",
              "pairs", "train_units", "balance_sources", "pair_queries", "pair_weight", "warmup_ratio"):
        require(metadata[k] == base[k], "Configuration mismatch: "+k)
    require(not metadata["smoke"] and metadata["pairs"] == PAIRS and metadata["train_units"] == UNITS and
            metadata["size"] == 768 and metadata["seed"] == seed and metadata.get("nir_mode", "rgb") == mode,
            "Wrong training protocol")
    sha = checksum(path/"final/rs.safetensors")
    last = path/f"checkpoint-{UNITS//4}"
    require(sha == checksum(last/"rs.safetensors") and parse(last/"trainer_state.json")["global_step"] == UNITS//4,
            "Incomplete training")
    if name == "rgb":
        require(sha == RGB, "Previous RGB control changed")
    state = load_file(str(path/"final/rs.safetensors"))
    require(all(torch.isfinite(v).all().item() for v in state.values()), "Nonfinite weights")
    params = sum(v.numel() for v in state.values())
    extra = 0
    if mode != "rgb":
        extra = sum(p.numel() for p in SpectralFusion().parameters())
        require(metadata["nir_images"] == (1400 if mode == "dropout" else 2800) and
                metadata["nir_index_sha"] == TRAIN_NIR and
                metadata["nir_kd_weight"] == (.5 if mode == "distill" else 0.), "NIR protocol drift")
        for layer in ("local", "grid"):
            require(bool(state[f"spectral.{layer}.weight"].count_nonzero()), "Spectral projection inactive")
        if mode == "distill":
            logs = parse(last/"trainer_state.json")["log_history"]
            require(any(row.get("nir_kl", 0) > 0 for row in logs), "No active distillation in training logs")
    require(params == 52269550+extra, "Wrong parameter count")
    checked = dict(sha256=sha, parameters=params)
    if name == "rgb":
        require(parse(path/"checked.json") == checked, "Invalid previous RGB control")
    else:
        atomic(path/"checked.json", json.dumps(checked))
    print(name, checked, flush=True)


def train(name):
    import torch
    torch.set_num_threads(2)
    verify(name)
    ROOT.mkdir(exist_ok=True)
    if name != "rgb":
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "One available device required")
        train_run(folder(name), DIGESTS["diverse"], lambda resume: arguments(name, resume), init_hash=BASE)
    validate(name)


if __name__ == "__main__":
    train(sys.argv[1])
