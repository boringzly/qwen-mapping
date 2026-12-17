"""Held-out same-image test. Compare matching vs swapped query targets using ordinary inference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_rs.data import Instructions, model_inputs
from qwen_rs.model import decode
from qwen_rs.runtime import matches, open_checkpoint


def select_pairs(dataset, seed=42):
    """Uniformly pick two distinct labelled queries per eligible held-out image."""
    groups = defaultdict(dict)
    for i, (row, task, _, prompts) in enumerate(dataset.items):
        if task not in ("segment", "detect") or "category" not in row or len(prompts) != 1:
            continue
        if task == "detect" and not row["boxes"]:
            continue
        key = (task, str(row["dataset"]), row["group"], tuple(row["images"]))
        groups[key].setdefault(str(row["category"]), i)
    rng = random.Random(seed)
    for (task, source, *_), by_class in sorted(groups.items()):
        if len(by_class) < 2:
            continue
        a, b = rng.sample(sorted(by_class), 2)
        i, j = by_class[a], by_class[b]
        if dataset.items[i][-1] != dataset.items[j][-1]:
            yield task, source, i, j


def similarity(prediction, target, task):
    if task == "detect":
        return 2 * matches(prediction, target) / max(1, len(prediction) + len(target))
    gold = target[0, 0] > 0
    mask = prediction & (target[0, 0] >= 0)
    return (mask & gold).sum().item() / max(1, (mask | gold).sum().item())


@torch.no_grad()
def run(folder, root, device):
    model, meta = open_checkpoint(folder, device)
    dataset = Instructions(root, "val", meta["size"], meta["tuning"].get("native_fusion", False))
    results = defaultdict(lambda: dict(pairs=0, matched=0., swapped=0., wins=0, ties=0, losses=0))
    for task, source, i, j in select_pairs(dataset):
        samples = [dataset[i], dataset[j]]
        preds = []
        for s in samples:
            p = model(**model_inputs(s, device), prompt=s["prompt"])
            if p["task"] == task:
                answer = decode(p, s["size"], .3)
                preds.append(answer if task == "detect" else answer.cpu())
            else:
                preds.append([] if task == "detect" else torch.zeros_like(s["target"][0, 0], dtype=torch.bool))
        scores = [sum(similarity(preds[k], samples[k ^ flip]["target"], task)
                      for k in (0, 1)) / 2 for flip in (0, 1)]
        row = results[f"{task}/{source}"]
        row["pairs"] += 1
        row["matched"] += scores[0]
        row["swapped"] += scores[1]
        diff = scores[0] - scores[1]
        row["ties" if abs(diff) < 1e-8 else "wins" if diff > 0 else "losses"] += 1
    for row in results.values():
        for k in ("matched", "swapped"):
            row[k] /= row["pairs"]
    return dict(size=meta["size"], seed=42, threshold=.3, sources=dict(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/data/blue17"))
    args = parser.parse_args()
    scores = run(args.run/"final", args.data, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if not scores["sources"]:
        raise ValueError("No same-image multi-category examples")
    output = json.dumps(scores, ensure_ascii=False, indent=2)
    (args.run/"query-check.json").write_text(output, encoding="utf8")
    print(output)
