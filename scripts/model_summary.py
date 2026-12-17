"""Count unique tensors in the actual interpreter, without allocating the full weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig

from qwen_rs.backbone import Backbone, FAMILIES, Tuning
from qwen_rs.model import Interpreter
from scripts.night import atomic, parse, require


def describe(folder):
    meta = parse(folder/"rs.json")
    cfg = AutoConfig.from_pretrained(meta["model"], local_files_only=True)
    with torch.device("meta"):
        net = FAMILIES[cfg.model_type](cfg).model
        original = sum(p.numel() for p in net.parameters())
        model = Interpreter(Backbone(net, None, Tuning(**meta["tuning"])))
    groups = Counter()
    train = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            group = name.split(".")[2 if name.startswith("backbone.") else 0]
            groups[group] += p.numel()
            train[name] = list(p.shape)
    with safe_open(folder/"rs.safetensors", framework="pt") as file:
        require({k: file.get_slice(k).get_shape() for k in file.keys()} == train, "Checkpoint count mismatch")
    require(model.backbone.spec == meta["spec"], "Architecture changed")
    total = sum(p.numel() for p in model.parameters())
    return dict(base=original, total=total, train=sum(groups.values()), groups=groups,
                frozen=total-sum(groups.values()), spec=model.backbone.spec, tuning=meta["tuning"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, default=Path("runs/adaptive-v1/model-summary.json"))
    args = cli.parse_args()
    result = describe(args.folder)
    if args.out.exists():
        require(result == parse(args.out), "Earlier parameter counts differ")
    atomic(args.out, json.dumps(result, indent=2))
    print(result)
