"""Trainable-only checkpoints, shared model construction, and end-to-end evaluation."""
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torchvision.ops import box_iou

from .backbone import Backbone, Tuning, load_model
from .model import Interpreter, TASKS, decode


def build(name, tune, device):
    tiny = name in ("tiny-moe", "tiny-dense")
    dtype = torch.float32
    if device.type == "cuda" and not tiny:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    net, tokenizer = load_model(name, dtype)
    return Interpreter(Backbone(net, tokenizer, tune)).to(device)


def params(model, tiny):
    if tiny:
        return model.state_dict()
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def save(model, folder, settings):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = params(model, settings["smoke"])
    tensors = {k: p.detach().cpu().contiguous() for k, p in state.items()}
    save_file(tensors, str(folder/"rs.safetensors"))
    meta = dict(settings, spec=model.backbone.spec, tasks=TASKS, version=1)
    (folder/"rs.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")


def restore(model, folder, settings):
    folder = Path(folder)
    if (settings["spec"] != model.backbone.spec or settings["version"] != 1
            or list(settings["tasks"]) != list(TASKS)):
        raise ValueError("Incompatible architecture. Train a fresh adapter on the selected base.")
    updates = load_file(str(folder/"rs.safetensors"))
    if updates.keys() != params(model, settings["smoke"]).keys():
        raise ValueError("Missing or unexpected checkpoint tensors")
    model.load_state_dict(updates, strict=settings["smoke"])


def open_checkpoint(folder, device, model_name=None):
    meta = json.loads((Path(folder)/"rs.json").read_text(encoding="utf8"))
    model = build(model_name or meta["model"], Tuning(**meta["tuning"]), device)
    restore(model, folder, meta)
    return model.eval(), meta


def matches(boxes, gold):
    if not boxes or not gold:
        return 0
    iou = box_iou(torch.tensor([x["xyxy"] for x in boxes]), torch.tensor(gold).float())
    count = 0
    for row in iou:  # NMS returns descending confidence
        j = row.argmax()
        if row[j] >= .5:
            count += 1
            iou[:, j] = -1
    return count


@torch.no_grad()
def evaluate(model, dataset, device, threshold):
    """Evaluate free routing. Report empty-image and intent errors separately."""
    model.eval()
    totals = defaultdict(lambda: dict(n=0, routed=0, tp=0, fp=0, fn=0, empty=0, empty_errors=0))
    confusion = {t: {s: 0 for s in TASKS} for t in TASKS}
    wordings = {}
    for r in dataset:
        pred = model(r["images"].to(device), r["prompt"])
        task, truth = r["task"], r["target"]
        confusion[task][pred["task"]] += 1
        wordings[(task, r["prompt"])] = pred["task"]
        correct = pred["task"] == task
        item = totals[task + "/" + r["variant"]]
        item["n"] += 1
        item["routed"] += int(correct)
        if task == "detect":
            boxes = decode(pred, r["size"], threshold) if correct else []
            tp = matches(boxes, truth)
            positives, predicted = len(truth), len(boxes)
        else:
            valid = truth[0, 0] >= 0
            gold = truth[0, 0] > 0
            mask = decode(pred, r["size"]).cpu() if correct else torch.zeros_like(gold)
            mask = mask & valid
            tp = (gold & mask).sum().item()
            positives, predicted = gold.sum().item(), mask.sum().item()
        item["tp"] += tp
        item["fp"] += predicted-tp
        item["fn"] += positives-tp
        if not positives:
            item["empty"] += 1
            item["empty_errors"] += int(not correct or predicted != 0)
    for group, row in totals.items():
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        row["route_accuracy"] = row["routed"]/row["n"]
        if group.startswith("detect/"):
            row["f1_at_50"] = 2*tp/max(2*tp+fp+fn, 1)
        else:
            row["foreground_iou"] = tp/max(tp+fp+fn, 1)
            row["foreground_f1"] = 2*tp/max(2*tp+fp+fn, 1)
    mistakes = [dict(prompt=p, expected=t, predicted=v) for (t, p), v in wordings.items() if t != v]
    return dict(metrics=dict(totals), true_by_predicted=confusion, distinct_prompts=len(wordings),
                prompt_accuracy=1-len(mistakes)/len(wordings), route_errors=mistakes)
