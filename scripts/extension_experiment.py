"""One 4B RGB continuation per cohort, using unmodified ms-swift training parameters."""
import json
from pathlib import Path
import sys

from scripts.land_experiment import LAND, PAIRS, UNITS, DIGESTS, TRAIN, VALID, arguments as original
from scripts.night import atomic, checksum, check_val, check_weights, evaluate, parse, require, train_run
from scripts.nir_experiment import RGB, folder as prior

ROOT = Path("runs/extension-v1")
DATA = Path("/data/seg-1218-v1/abc")
PARENT = prior("rgb")
ARMS = ("A", "B", "C")
AUDIT = "a3da11995b98d222ece5c88a0338ce371a1436b10f4e30398e14a6b4ad930ae4"


def audit():
    require(checksum(DATA/"audit.json") == AUDIT, "Frozen split changed")
    return parse(DATA/"audit.json")


def folder(name):
    require(name in (*ARMS, "prior"), "Unknown experiment")
    return PARENT if name == "prior" else ROOT/name


def dataset(name):
    return LAND/"diverse" if name == "A" else DATA/name


def arguments(name, resume=None):
    require(name in ARMS, "Invalid training group")
    args = original("diverse", resume)
    if not resume:
        args[args.index("--init-from")+1] = str(PARENT/"final")
    args[args.index("--out")+1] = str(folder(name))
    args[args.index("--data")+1] = str(dataset(name))
    return args


def plan(name):
    digest = DIGESTS["diverse"] if name == "A" else audit()["train"][name]
    require(checksum(dataset(name)/TRAIN) == digest, "Training manifest changed")
    check_val(dataset(name), VALID)
    return dict(args=arguments(name), init=RGB, train=digest)


def weights(name):
    base = folder(name)
    sha = checksum(base/"final/rs.safetensors")
    require(sha == parse(base/"checked.json")["sha256"], "Model changed")
    if name == "prior":
        require(sha == RGB, "Wrong starting checkpoint")
    else:
        require(parse(base.with_suffix(".plan.json")) == plan(name), "Plan changed")
    return sha


def train(name):
    weights("prior")
    info = plan(name)
    path = folder(name)
    train_run(path, info["train"], lambda resume: arguments(name, resume), init_hash=RGB)
    checked = check_weights("equal", folder=path, native=True, pairs=PAIRS, units=UNITS)
    meta = parse(path/"final/rs.json")
    ref = parse(PARENT/"final/rs.json")
    for k in ("model", "spec", "tasks", "lr", "vision_lr", "native_lr", "pos_weights", "warmup_ratio",
              "balance_sources", "pair_queries", "pair_weight", "checkpoint_text"):
        require(meta[k] == ref[k], "Changed hyperparameter: "+k)
    require(meta["tuning"] == dict(ref["tuning"], spectral=False) and meta["nir_mode"] == "rgb"
            and checked["parameters"] == 52269550, "Expected matching RGB model")
    state = parse(path/f"checkpoint-{UNITS//4}"/"trainer_state.json")
    require(state["global_step"] == UNITS//4 and state["epoch"] == 1, "Unfinished training")
    atomic(path/"checked.json", json.dumps(checked))
    print(name, checked, flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    require(torch.cuda.device_count() == 1, "Use one isolated GPU")
    name, phase = sys.argv[1:]
    ROOT.mkdir(exist_ok=True)
    if phase == "train":
        train(name)
    elif phase in ("change", "legacy") and name in ARMS:
        weights(name)
        evaluate(name, phase, root=ROOT, diagnostics=True)
    elif phase == "segment":
        from scripts.extension_eval import run
        run(name)
    else:
        raise ValueError("Unknown phase")
