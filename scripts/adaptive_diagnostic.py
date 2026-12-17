"""Inference interventions on the adaptive checkpoint. Never retrain or choose thresholds."""
import json
from collections import defaultdict

import torch

from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.adaptive_experiment import ROOT, SCENES, checks
from scripts.dashboard import checked
from scripts.night import EVAL, atomic, checksum, parse, require


@torch.no_grad()
def run():
    path = ROOT/"diagnostic.json"
    folder = ROOT/"adaptive"
    checks()
    sha = checksum(folder/"final/rs.safetensors")
    require(sha == parse(folder/"checked.json")["sha256"], "Unverified model")
    require(not path.exists(), "Diagnostic already complete")
    scenes = checked(folder/"scenes", "scenes", sha)
    legacy = checked(folder/"legacy", "legacy", sha)
    require(scenes and legacy, "Missing reference")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    model, meta = open_checkpoint(folder/"final", device)
    require(meta["size"] == 768 and model.small_head is not None and model.adaptive_fusion is not None,
            "Unexpected architecture")
    data = Instructions(EVAL["legacy"][0], "val", 768, native=True)
    new = Instructions(SCENES/"half", "val", 768, native=True)
    gates = defaultdict(list)
    diffs = []
    previous = None
    active = None

    def fixed_gate(module, inputs, out):
        nonlocal previous
        gates[active].append(out.mean().item())
        if active == "scenes":
            if previous is None:
                previous = out
            else:
                diffs.append((previous-out).abs().mean().item())
                previous = None
        return torch.ones_like(out)

    def samples():
        nonlocal active
        active = "scenes"
        for i, (row, *_) in enumerate(new.items):
            if i % 2:
                other = new.items[i-1][0]
                require(other["images"] == row["images"] and other["query"] != row["query"], "Changed pairing")
            yield dict(new[i], source=active)
        active = "crown"
        for i, (row, *_) in enumerate(data.items):
            if row["dataset"] == 32:
                yield dict(data[i], source=active)

    hook = model.adaptive_fusion.register_forward_hook(fixed_gate)
    try:
        off = evaluate(model, samples(), device, .3, diagnostics=True)
    finally:
        hook.remove()
    require(not off["route_errors"] and len(diffs) == 400 and len(gates["crown"]) == 200, "Check gate counts")
    print("evaluated fixed gate", len(diffs), flush=True)
    model.small_head = None
    subset = (data[i] for i, (_, task, *_) in enumerate(data.items) if task == "detect")
    main = evaluate(model, subset, device, .3, diagnostics=True)
    require(not main["route_errors"], "Inspect detection routes")

    def same(a, b):
        require(a["n"] == b["n"] == a["routed"] == b["routed"]
                and a["tp"]+a["fn"] == b["tp"]+b["fn"], "Inconsistent labels")

    key = "segment/default"
    same(off["by_source"][key+"/scenes"], scenes["metrics"][key])
    same(off["by_source"][key+"/crown"], legacy["by_source"][key+"/32"])
    det = "detect/default"
    same(main["metrics"][det], legacy["metrics"][det])
    for report in (main, legacy):
        require(report["spatial_diagnostics"][det]["small"] == 914, "Small population changed")
    summary = dict(
        fixed=off["by_source"][key+"/scenes"]["foreground_iou"], gated=scenes["metrics"][key]["foreground_iou"],
        fixedEdge=off["spatial_diagnostics"][key+"/scenes"]["boundary_f1"],
        gatedEdge=scenes["spatial_diagnostics"][key]["boundary_f1"],
        fixedCrown=off["spatial_diagnostics"][key+"/crown"]["boundary_f1"],
        gatedCrown=legacy["spatial_diagnostics"][key+"/32"]["boundary_f1"],
        gateScenes=sum(gates["scenes"])/800, gateCrown=sum(gates["crown"])/200, gateDiff=sum(diffs)/400,
        mainHits=main["spatial_diagnostics"][det]["small_hit"], bothHits=legacy["spatial_diagnostics"][det]["small_hit"],
        mainFP=main["metrics"][det]["fp"], bothFP=legacy["metrics"][det]["fp"],
        mainF1=main["metrics"][det]["f1_at_50"], bothF1=legacy["metrics"][det]["f1_at_50"])
    print(summary, flush=True)
    atomic(path, json.dumps(dict(sha256=sha, summary=summary, fixed=off, main=main), indent=2))


if __name__ == "__main__":
    run()
