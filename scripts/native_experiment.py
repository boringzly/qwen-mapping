"""Two matched continuation runs and spatial diagnostics on unchanged validation data."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from scripts.night import (BASE, BASE_HASH, EVAL, OUT as PREVIOUS, PHASES, POOL, atomic,
                           check_val, check_weights, checksum, evaluate, parse, require, train_args, train_run)

ROOT = Path("runs/native-v1")
CONTROL = ("equal", "deep")
VARIANTS = {"native": 0., "focus": .25}
MANIFEST = "8ff0c5a03b9c07995ea70936580d1604f2626ea201a500ccf4d7e128e2260a3d"


def arguments(name, resume=None):
    args = train_args("equal", resume)
    args[args.index("--out")+1] = str(ROOT/name)
    return [*args, "--native-fusion", "--native-lr", ".0005", "--focus-weight", str(VARIANTS[name])]


def check_spatial(report):
    d = report["spatial_diagnostics"]
    require(d["detect/default"]["small"] == 914, "Small object population changed")
    for key, fields in (("detect/default", ("small", "small_hit")),
                        ("segment/default", ("gold_hit", "gold_edges", "pred_hit", "pred_edges"))):
        for field in fields:
            require(d[key][field] == sum(v[field] for k, v in d.items() if k.startswith(key+"/")),
                    "Spatial diagnostic totals differ")
    return d["segment/default"]["gold_edges"]


def step(name, phase):
    message = f"{datetime.now(timezone.utc).isoformat()} {name} {phase}"
    print(message, flush=True)
    atomic(ROOT/(name+".state"), message+"\n")


def wording(name):
    step(name, "wording")
    folder = (PREVIOUS if name in CONTROL else ROOT)/name
    path = ROOT/name/"wording.json"
    if not path.exists():
        subprocess.run([sys.executable, "-m", "scripts.wording_probe", str(folder), str(path)],
                       check=True, timeout=1800)
    pilot, alt = parse(folder/"pilot/result.json"), parse(path)
    require(alt["manifest"] == EVAL["pilot"][1] and alt["threshold"] == .3, "Protocol mismatch")
    for k, truth in pilot["by_source"].items():
        row = alt["by_source"][k]
        require(row["n"] == truth["n"] and row["tp"]+row["fn"] == truth["tp"]+truth["fn"],
                "Changed instructions altered the targets")


def controls(name):
    step(name, "legacy")
    evaluate(name, "legacy", root=ROOT, weights_root=PREVIOUS, diagnostics=True)
    report = parse(ROOT/name/"legacy/result.json")
    check_spatial(report)
    old = parse(PREVIOUS/name/"legacy/result.json")
    for key in ("metrics", "by_source", "detector_thresholds", "true_by_predicted"):
        require(report[key] == old[key], "Legacy output drift: "+key)
    wording(name)
    step(name, "complete")


def run(name):
    import torch
    require(torch.cuda.device_count() == 1, "Run one experiment per GPU")
    torch.set_num_threads(2)
    for dataset, digest, _ in EVAL.values():
        check_val(dataset, digest)
    if name in CONTROL:
        controls(name)
        return
    require(checksum(BASE/"final/rs.safetensors") == BASE_HASH, "Starting checkpoint changed")
    require(checksum(POOL/"equal/instructions_train.jsonl") == MANIFEST, "Training population changed")
    folder = ROOT/name
    step(name, "train")
    train_run(folder, MANIFEST, lambda resume: arguments(name, resume))
    info = check_weights("equal", folder=folder, native=True)
    meta = parse(folder/"final/rs.json")
    require(meta["focus_weight"] == VARIANTS[name] and meta["native_lr"] == .0005, "Native settings changed")
    atomic(folder/"checked.json", json.dumps(info))
    print(name, info, flush=True)
    for phase in PHASES:
        step(name, phase)
        evaluate(name, phase, root=ROOT, diagnostics=True)
        if phase == "legacy":
            check_spatial(parse(folder/phase/"result.json"))
    step(name, "queries")
    if not (folder/"query-check.json").exists():
        subprocess.run([sys.executable, "scripts/check_queries.py", "--run", str(folder)],
                       check=True, timeout=1800)
    query = parse(folder/"query-check.json")
    for key, n in (("segment/3", 400), ("detect/22", 176), ("detect/11", 1)):
        require(query["sources"][key]["pairs"] == n, "Unexpected query test size")
    wording(name)
    step(name, "complete")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=(*CONTROL, *VARIANTS))
    args = cli.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    run(args.name)
