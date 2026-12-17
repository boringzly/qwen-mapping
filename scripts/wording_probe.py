"""Keep pilot images and labels fixed and replace only the instruction text."""
import argparse
import json
from pathlib import Path

import torch

from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.night import EVAL, POOL, atomic, check_val, read, require


def rephrase(row):
    if row["task"] == "change":
        return "比一比这两张图，把地物有变化的部分标出来。"
    category = row["query"]
    if row["task"] == "segment":
        return f"图里哪些像素属于{category}？把这些像素涂白，其他地方涂黑。"
    if row["task"] == "detect":
        return f"帮我找找这张图上的{category}，每个目标都画一个矩形框。"
    raise ValueError(row["task"])


def run(folder, output):
    data, manifest, n = EVAL["pilot"]
    check_val(data, manifest)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    model, meta = open_checkpoint(folder/"final", device)
    ds = Instructions(data, "val", meta["size"], meta["tuning"].get("native_fusion", False))
    train = {r["instruction"] for root in (POOL/"equal", EVAL["legacy"][0])
             for r in read(root/"instructions_train.jsonl")}
    require(len(ds) == n, "Pilot changed")
    for row, _, _, prompts in ds.items:
        text = rephrase(row)
        require(text not in prompts and text not in train, "Wording seen in original manifests")
        prompts[:] = [text]
    report = evaluate(model, ds, device, .3)
    report.update(threshold=.3, split="val", smoke=meta["smoke"], manifest=manifest)
    atomic(output, json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    require(not args.output.exists(), "Result already exists")
    run(args.folder, args.output)
