"""Two matched joint4 continuations. Training changes only the local loss coefficient."""
import json
import sys

from scripts.coverage_data import DATA, DIGEST, ROOT
from scripts.night import atomic, checksum, check_val, evaluate, parse, require, train_run
from scripts.refine import PREVIOUS, PARENTS, PILOT, TRAIN, VALID, args as original_args

INIT = PREVIOUS/"joint4"/"final"
SHA = PARENTS["joint4"]
STEPS = 2742
WEIGHTS = {"control": 0., "local": .25}


def setup(name):
    arm = name.removeprefix("pilot_")
    return WEIGHTS[arm], PILOT if name != arm else STEPS


def args(name, resume=None):
    weight, steps = setup(name)
    cmd = original_args("joint4-" + ("pilot_control" if steps == PILOT else "control"), resume)
    cmd[cmd.index("--data")+1] = str(DATA)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    return cmd + (["--tile-overlap", str(weight)] if weight else [])


def verify(name):
    import torch
    from safetensors.torch import load_file
    weight, n = setup(name)
    dest = ROOT/name
    final = dest/"final"
    last = dest/f"checkpoint-{n}"
    state = parse(last/"trainer_state.json")
    require(parse(dest.with_suffix(".plan.json")) == dict(args=args(name), train=DIGEST, init=SHA),
            "Unexpected plan")
    sha = checksum(final/"rs.safetensors")
    require(state["global_step"] == state["max_steps"] == n and (n == PILOT or state["epoch"] == 1)
            and sha == checksum(last/"rs.safetensors"), "Unfinished training")
    meta = parse(final/"rs.json")
    ref = parse(INIT/"rs.json")
    require(all(meta[k] == ref[k] for k in ("model", "size", "tasks", "spec", "pos_weights", "pair_weight"))
            and dict({"mask_refine": False}, **meta["tuning"]) == dict({"mask_refine": False}, **ref["tuning"])
            and meta["nir_mode"] == "rgb" and not meta["smoke"] and meta["seed"] == 42
            and meta["train_units"] == 10968 and meta["pairs"] == 3532
            and meta["land_d4"] and meta["date_jitter"]
            and meta.get("tile_overlap", 0.) == weight, "Model or data changed")
    cmd = args(name)
    for key in ("lr", "vision_lr", "native_lr", "land_contour", "land_exclusion", "change_tversky",
                "seg_focus", "change_rescue", "change_guard", "land_sides"):
        flag = "--"+key.replace("_", "-")
        require(meta.get(key, 0.) == (float(cmd[cmd.index(flag)+1]) if flag in cmd else 0.),
                "Unexpected setting: "+key)
    params = load_file(str(final/"rs.safetensors"))
    require(all(torch.isfinite(t).all().item() for t in params.values()), "Nonfinite weights")
    return dict(sha256=sha, parameters=sum(p.numel() for p in params.values()))


def run(name, phase):
    import torch
    torch.set_num_threads(2)
    require(torch.cuda.device_count() == 1, "One GPU per lane")
    folder = ROOT/name
    _, n = setup(name)
    if phase == "train":
        require(checksum(DATA/TRAIN) == parse(ROOT/"audit.json")["train"] == DIGEST, "Source drift")
        check_val(DATA, VALID)
        require(checksum(INIT/"rs.safetensors") == SHA, "Parent drift")
        train_run(folder, DIGEST, lambda resume: args(name, resume), init_hash=SHA)
        record = verify(name)
        atomic(folder/"checked.json", json.dumps(record))
        print(name, record, flush=True)
        return
    record = verify(name)
    require(parse(folder/"checked.json") == record, "Unverified weights")
    if phase == "panel" and n == PILOT:
        from scripts.refine_panel import measure
        measure(name, folder, record["sha256"], results_root=ROOT)
    elif phase == "segment" and n == STEPS:
        from scripts.extension_eval import run as segment
        segment(name, base=folder, results_root=ROOT, digest=record["sha256"])
    elif phase in ("change", "legacy") and n == STEPS:
        evaluate(name, phase, root=ROOT, diagnostics=True)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    run(*sys.argv[1:])
