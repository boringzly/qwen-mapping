"""Replay the broad validation requests to measure same-image switching and fine-label recall."""
from collections import Counter, defaultdict
import json
import sys

import numpy as np
from PIL import Image
import torch

from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.land_data import CATEGORIES, GROUPS, remap
from scripts.land_experiment import LAND, ROOT, VALID, check_broad
from scripts.mask_stress import ARMS
from scripts.native_report import table
from scripts.night import atomic, checksum, check_val, parse, require


def pair_metrics(a, b):
    """On images with two nonempty queries compare correct and exchanged truth masks."""
    pred_a, gold_a = a
    pred_b, gold_b = b
    def iou(p, g):
        return int((p & g).sum()) / max(1, int((p | g).sum()))
    matched = (iou(pred_a, gold_a)+iou(pred_b, gold_b))/2
    swapped = (iou(pred_a, gold_b)+iou(pred_b, gold_a))/2
    return matched, swapped


class Detail:
    def __init__(self, ds):
        self.root = ds.root
        self.rows = {r["id"]: r for r, *_ in ds.items}
        self.pending = {}
        self.fine = defaultdict(Counter)
        self.groups = defaultdict(set)
        self.switch = Counter()

    def __call__(self, sample, mask):
        row = self.rows[sample["id"]]
        k = row["foreground"]
        pred = mask.numpy().astype(bool)
        gold = (sample["target"][0, 0].numpy() > 0)
        # The paired pilot images link to their original tiles. This PNG retains the 30 codes.
        path = (self.root/row["images"][0]).resolve().with_suffix(".png")
        with Image.open(path) as img:
            fine = np.array(img)
        with Image.open(self.root/row["mask"]) as img:
            require(np.array_equal(remap(fine), np.asarray(img)), "Child-to-parent mask changed")
        require(np.array_equal(gold, np.isin(fine, GROUPS[k-1])), "Unexpected child codes")
        hist = np.bincount(fine.ravel(), minlength=256)
        hits = np.bincount(fine[pred], minlength=256)
        for c in GROUPS[k-1]:
            n = int(hist[c])
            if n >= 512:
                self.groups[c].add(row["group"])
            self.fine[c].update(pixels=n, hits=int(hits[c]), windows=int(n >= 512))
        key = row["images"][0]
        if key not in self.pending:
            self.pending[key] = (pred, gold, k)
            return
        p, g, other = self.pending.pop(key)
        require(k != other and not (g & gold).any(), "Paired queries need disjoint targets")
        if g.any() and gold.any():
            m, s = pair_metrics((p, g), (pred, gold))
            self.switch.update(n=1, matched=m, swapped=s, wins=int(m > s+1e-8), ties=int(abs(m-s) <= 1e-8))

    def finish(self):
        require(not self.pending and self.switch["n"] == 300, "Incomplete positive pairs")
        return dict(pairs=dict(self.switch), children={str(c): dict(**r, groups=len(self.groups[c]))
                                                      for c, r in self.fine.items()})


def validate(folder, summary):
    ref = folder/"broad/result.json"
    digest = checksum(ref)
    require(parse(ref.with_name("checked.json")) == dict(manifest=VALID, result=digest), "Reference changed")
    base = parse(ref)
    sha = parse(folder/"checked.json")["sha256"]
    check_broad(base, sha, "broad")
    require(summary["reference"] == digest and summary["weight"] == sha, "Wrong evaluation reference")
    expected = {str(c) for group in GROUPS for c in group}
    require(set(summary["children"]) == expected and summary["pairs"]["n"] == 300, "Incomplete results")
    for k, group in enumerate(GROUPS, 1):
        rows = [v for name, v in base["by_source"].items() if name.startswith(f"segment/default/{k}@")]
        child = [summary["children"][str(c)] for c in group]
        require(sum(v["tp"]+v["fn"] for v in rows) == sum(c["pixels"] for c in child) and
                sum(v["tp"] for v in rows) == sum(c["hits"] for c in child), "Class totals changed")
    return summary


def run(name):
    require(name in ARMS and torch.cuda.device_count() == 1, "Select one device and a verified arm")
    check_val(LAND/"diverse", VALID)
    folder = ROOT/name
    dest = folder/"broad/detail.json"
    if not dest.exists():
        torch.set_num_threads(2)
        sha = checksum(folder/"final/rs.safetensors")
        require(sha == parse(folder/"checked.json")["sha256"], "Weights changed")
        device = torch.device("cuda")
        model, meta = open_checkpoint(folder/"final", device)
        require(meta["size"] == 768 and not meta["smoke"], "Wrong model")
        ds = Instructions(LAND/"diverse", "val", 768, native=True)
        observer = Detail(ds)
        trial = evaluate(model, ds, device, .3, segment_observer=observer)
        ref = dest.with_name("result.json")
        original = parse(ref)
        require(trial["metrics"] == original["metrics"] and trial["route_errors"] == original["route_errors"],
                "Replay disagrees with released scores")
        summary = dict(**observer.finish(), reference=checksum(ref), weight=sha)
        validate(folder, summary)
        atomic(dest, json.dumps(summary, indent=2))
    validate(folder, parse(dest))
    atomic(dest.with_name("detail-check.json"), json.dumps(dict(sha256=checksum(dest))))
    print(name, "verified", flush=True)


def summaries(labels):
    data = {}
    for name in ARMS:
        folder = ROOT/name
        dest = folder/"broad/detail.json"
        if not dest.with_name("detail-check.json").is_file():
            return None
        require(checksum(dest) == parse(dest.with_name("detail-check.json"))["sha256"], "Audit digest mismatch")
        data[name] = validate(folder, parse(dest))
    switches = {}
    for name, record in data.items():
        p = record["pairs"]
        switches[name] = dict(matched=p["matched"]/p["n"], swapped=p["swapped"]/p["n"],
                              wins=p["wins"], ties=p["ties"], pairs=p["n"])
    rows = []
    for name, group in zip(CATEGORIES, GROUPS):
        if len(group) == 1:
            continue
        for c in group:
            entries = [data[n]["children"][str(c)] for n in ARMS]
            a = entries[0]
            require(len({(r["windows"], r["groups"], r["pixels"]) for r in entries}) == 1,
                    "Child support drift")
            rows.append(dict(parent=name, child=labels[str(c)], windows=a["windows"], groups=a["groups"],
                             recall={n: r["hits"]/r["pixels"] if r["pixels"] else None for n, r in zip(ARMS, entries)}))
    return dict(switch=switches, fine=rows)


def tables(audit):
    pairs = [[n, p["matched"], p["swapped"], p["wins"], p["ties"]] for n, p in audit["switch"].items()]
    children = [[r["parent"], r["child"], r["windows"], r["groups"],
                 *(r["recall"][n] if r["recall"][n] is not None else "—" for n in ARMS)] for r in audit["fine"]]
    return ["## 同图换类与大类内部覆盖",
            "复跑 1,000 条原指令，核对逐类命中像素与主验证结果一致。只在两类都出现的 300 张图上，"
            "先按指令分别计算 IoU，再交换两张真值重算，图与图等权。胜出表示正确配对的平均 IoU 高于交换后。",
            table(["版本", "匹配 IoU", "交换 IoU", "胜出 / 300", "持平"], pairs),
            "询问大类时，原标注中各细类的像素被找回多少。召回率分母含所有该细类有效像素，"
            "窗口和空间组只计该细类至少 512 像素的图。少量空间组的结果只能作线索。"
            "召回率高也可能是分割范围过大，需配合大类精确率看。这项测试不要求模型说出细类名称。",
            table(["指令", "内部细类", "窗口", "空间组", *ARMS], children)]


if __name__ == "__main__":
    run(sys.argv[1])
