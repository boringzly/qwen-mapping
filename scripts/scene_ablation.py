"""Diagnostic only: suppress the final local logit residual with all trained weights fixed."""
import argparse
import json

import torch

from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.night import EVAL, atomic, check_val, checksum, parse, require
from scripts.scene_experiment import ARMS, DATA, FOLDERS, HASHES, ROOT


def ablate(name):
    folder = FOLDERS[name]
    out = ROOT/name/"without-local.json"
    require(not out.exists(), "Diagnostic already exists")
    check_val(*EVAL["legacy"][:2])
    check_val(DATA/"half", HASHES["val"])
    weights = checksum(folder/"final/rs.safetensors")
    require(weights == parse(folder/"checked.json")["sha256"], "Unverified model")
    device = torch.device("cuda")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.53)
    model, meta = open_checkpoint(folder/"final", device)
    require(model.native_fusion is not None and meta["size"] == 768, "Missing native fusion")

    def sample():
        for k, path in (("crown", EVAL["legacy"][0]), ("scenes", DATA/"half")):
            data = Instructions(path, "val", 768, native=True)
            for i, (row, *_) in enumerate(data.items):
                if k == "scenes" or str(row["dataset"]) == "32":
                    example = data[i]
                    example["source"] = k
                    yield example

    seen = 0

    def suppress(module, args, result):
        nonlocal seen
        seen += 1
        return torch.zeros_like(result)

    handle = model.native_fusion.register_forward_hook(suppress)
    try:
        result = evaluate(model, sample(), device, .3, diagnostics=True)
    finally:
        handle.remove()
    require(seen == 1000 and not result["route_errors"], "Inspect routing or missing residuals")
    result["sha256"] = weights
    for source, ref, key in (("crown", folder/"legacy", "segment/default/32"),
                             ("scenes", ROOT/name/"scenes", "segment/default")):
        gold = parse(ref/"result.json")
        previous = gold["by_source" if source == "crown" else "metrics"][key]
        group = "segment/default/"+source
        current = result["by_source"][group]
        require(current["n"] == previous["n"] and current["tp"]+current["fn"] == previous["tp"]+previous["fn"]
                and result["spatial_diagnostics"][group]["gold_edges"] == gold["spatial_diagnostics"][key]["gold_edges"],
                "Different evaluation samples")
        print(name, source, current["foreground_iou"], result["spatial_diagnostics"][group]["boundary_f1"])
    atomic(out, json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("native", *ARMS))
    ablate(cli.parse_args().name)
