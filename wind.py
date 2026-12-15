"""Launch MS-SWIFT 4.x and evaluate its JSON box outputs using held-out pixel annotations."""
import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path


def parse(response, size):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.strip(), flags=re.I)
    data = json.loads(s)
    if not isinstance(data, list):
        raise ValueError("Expected array")
    boxes = []
    for obj in data:
        coords = obj["bbox_2d"]
        if obj["label"] != "风机" or not isinstance(coords, list) or len(coords) != 4:
            raise ValueError("Invalid box")
        if not all(type(x) in (int, float) and 0 <= x <= 1000 for x in coords):
            raise ValueError("Invalid coordinate")
        if coords[0] >= coords[2] or coords[1] >= coords[3]:
            raise ValueError("Empty box")
        boxes.append([x*d/1000 for x, d in zip(coords, size*2)])
    return boxes


def iou(a, b):
    area = lambda r: (r[2]-r[0])*(r[3]-r[1])
    iw = max(0, min(a[2], b[2])-max(a[0], b[0]))
    ih = max(0, min(a[3], b[3])-max(a[1], b[1]))
    return iw*ih/(area(a)+area(b)-iw*ih)


def score(truth, preds):
    if set(truth) != set(preds):
        raise ValueError(f"Missing/unknown IDs: {sorted(set(truth)^set(preds))[:5]}")
    tp = fp = fn = invalid = empty = empty_error = 0
    counts, hits = [0, 0], [0, 0]
    for key, record in truth.items():
        gold = record["boxes"]
        try:
            boxes = parse(preds[key], record["size"])
        except (ValueError, KeyError, TypeError, AttributeError):
            invalid += 1
            boxes = None
        if not gold:
            empty += 1
            empty_error += int(boxes != [])
        boxes = boxes or []
        pairs = sorted(((iou(a, b["xyxy"]), i, j) for i, a in enumerate(boxes)
                        for j, b in enumerate(gold)), reverse=True)
        pred_used, matched = set(), set()
        for v, i, j in pairs:
            if v >= 0.5 and i not in pred_used and j not in matched:
                pred_used.add(i)
                matched.add(j)
        for i, g in enumerate(gold):
            counts[int(g["truncated"])] += 1
            hits[int(g["truncated"])] += int(i in matched)
        tp += len(matched)
        fp += len(boxes) - len(matched)
        fn += len(gold) - len(matched)
    def ratio(a, b):
        return a/b if b else None
    return dict(samples=len(truth), invalid_json_or_schema=invalid, tp=tp, fp=fp, fn=fn,
                precision50=ratio(tp, tp+fp), recall50=ratio(tp, tp+fn), f1_50=ratio(2*tp, 2*tp+fp+fn),
                intact_recall50=ratio(hits[0], counts[0]), truncated_recall50=ratio(hits[1], counts[1]),
                empty_image_error=ratio(empty_error, empty))


def read_predictions(file):
    results = {}
    for line in file.read_text(encoding="utf8").splitlines():
        entry = json.loads(line)
        image = entry["images"][0]
        path = image["path"] if isinstance(image, dict) else image
        k = Path(path).stem
        if k in results:
            raise ValueError(f"Duplicate ID: {k}")
        results[k] = entry["response"]
    return results


def launch(a):
    env = {**os.environ, "USE_SWIFT_V5": "0", "IMAGE_MAX_TOKEN_NUM": str(a.tokens)}
    train = a.action == "train"
    if train:
        env["NPROC_PER_NODE"] = str(a.gpus)
    else:
        env.pop("NPROC_PER_NODE", None)
    dataset = a.data.resolve()
    out = a.out.resolve()
    command = ["swift", "sft" if train else "infer", "--model", str(a.model.resolve()),
               "--torch_dtype", a.dtype, "--attn_impl", "sdpa"]
    if train:
        command += ["--dataset", "swift_train.jsonl", "--val_dataset", "swift_val.jsonl",
                    "--split_dataset_ratio", "0", "--tuner_type", "lora",
                    "--lora_rank", str(a.rank), "--lora_alpha", str(2*a.rank),
                    "--target_modules", "all-linear", "--freeze_vit", "true",
                    "--freeze_aligner", "true", "--gradient_checkpointing", "true",
                    "--per_device_train_batch_size", str(a.batch), "--per_device_eval_batch_size", "1",
                    "--gradient_accumulation_steps", str(a.accumulate), "--learning_rate", str(a.lr),
                    "--num_train_epochs", str(a.epochs), "--max_length", str(a.max_length),
                    "--eval_strategy", "epoch", "--save_strategy", "epoch", "--logging_steps", "1",
                    "--output_dir", str(out)]
    else:
        if a.adapter:
            command += ["--adapters", str(a.adapter.resolve())]
        command += ["--val_dataset", "swift_test.jsonl", "--stream", "false",
                    "--max_new_tokens", "512", "--temperature", "0", "--result_path", str(out/"pred.jsonl")]
    if a.dry_run:
        print("cwd", dataset)
        print("USE_SWIFT_V5=0", "IMAGE_MAX_TOKEN_NUM=" + str(a.tokens),
              "NPROC_PER_NODE=" + str(a.gpus) if train else "", shlex.join(command))
        return
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run(command, env=env, cwd=dataset, check=True)
    if not train:
        gold = [json.loads(line) for line in (dataset/"wind_test.jsonl").read_text(encoding="utf8").splitlines()]
        metrics = score({r["id"]: r for r in gold}, read_predictions(out/"pred.jsonl"))
        (out/"metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print(metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["train", "infer"])
    cli.add_argument("--model", type=Path, required=True, help="local Qwen3-VL folder")
    cli.add_argument("--adapter", type=Path, help="LoRA checkpoint for inference")
    cli.add_argument("--data", type=Path, default=Path("data/demo"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--gpus", type=int, default=1, help="training processes per node")
    cli.add_argument("--batch", type=int, default=1)
    cli.add_argument("--accumulate", type=int, default=4)
    cli.add_argument("--tokens", type=int, default=512)
    cli.add_argument("--max-length", type=int, default=2048)
    cli.add_argument("--rank", type=int, default=8)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    if args.adapter and args.action == "train":
        cli.error("Use --adapter with infer")
    launch(args)
