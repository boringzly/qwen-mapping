"""Validate expert exports locally inside the project image. Never edit the training manifest."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.night import atomic, checksum, parse, require

DEFAULT = Path("runs/adaptive-v1/review/cache")
GRADES = ("可用", "需复核", "建议剔除", "无法判断")
TAGS = ("类别错标", "漏标", "多标", "边界偏移", "两期错位", "云雾阴影", "目标截断", "清晰度低", "类别歧义", "其他")
VOTES = ("A 更好", "B 更好", "相当", "都不好", "无法判断")


def separate(export, index, hashes):
    """Keep all decisions. Screen training preferences separately from validation and QC flags."""
    by_key = {row["key"]: row for row in index}
    require(len(by_key) == len(index), "Duplicate case key")
    records = export["records"]
    require(isinstance(records, dict) and records.keys() <= by_key.keys(), "Unknown case")
    output = {"train-quality": [], "val-analysis": [], "train-preference-candidates": []}
    seen = set()
    for key, note in records.items():
        case = by_key[key]
        split = case["split"]
        require(split in ("train", "val") and (case["mode"] == "train") == (split == "train"),
                "Invalid split")
        grade, tags = note.get("grade"), note.get("tags", [])
        text = note.get("note", "")
        require(grade is None or grade in GRADES, "Unknown quality level")
        require(isinstance(tags, list) and all(t in TAGS for t in tags), "Unknown tag")
        require(isinstance(text, str) and len(text) <= 1000, "Invalid note")
        prefs = []
        for pref in note.get("prefs", []):
            a, b, vote = pref["a"], pref["b"], pref["vote"]
            require(a in hashes and b in hashes and a != b and vote in VOTES, "Unknown comparison")
            require(pref["shaA"] == hashes[a] and pref["shaB"] == hashes[b], "Weight mismatch")
            pair = (key, *sorted([a, b]))
            require(pair not in seen, "Repeated vote for one pair")
            seen.add(pair)
            blind = pref["blind"]
            require(type(blind) is bool, "Unknown blinding state")
            if blind:
                order = ("replay", "adaptive") if int(key[:2], 16) % 2 else ("adaptive", "replay")
                require((a, b) == order, "Unexpected blind assignment")
            prefs.append(dict(a=a, b=b, vote=vote, blind=blind, shaA=hashes[a], shaB=hashes[b]))
            if split == "train" and grade == "可用" and not tags and blind and vote in VOTES[:2]:
                chosen, rejected = (a, b) if vote == VOTES[0] else (b, a)
                output["train-preference-candidates"].append(
                    dict(key=key, id=case["id"], chosen=chosen, rejected=rejected,
                         chosen_sha=hashes[chosen], rejected_sha=hashes[rejected]))
        if grade or tags or prefs or text:
            output["train-quality" if split == "train" else "val-analysis"].append(
                dict(key=key, id=case["id"], source=case["mode"], grade=grade, tags=tags, note=text, votes=prefs))
    return output


def process(file, cache, dest):
    require(file.stat().st_size <= 3000000, "Unexpected export size")
    payload = parse(file)
    index = cache/"index.json"
    require(payload["version"] == 1 and payload["inventory"] == checksum(index), "Wrong review sample")
    models = {}
    for name in ("adaptive", "replay", "fresh", "half"):
        if (cache/(name+".json")).exists():
            models[name] = parse(cache/(name+".json"))["sha"]
    output = separate(payload, parse(index), models)
    dest.mkdir(parents=True, exist_ok=False)
    for key, rows in output.items():
        atomic(dest/(key+".jsonl"), "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows))
    print({k: len(v) for k, v in output.items()})
    print(Counter(r["grade"] for r in output["train-quality"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("export", type=Path)
    cli.add_argument("--cache", type=Path, default=DEFAULT)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    process(args.export, args.cache, args.out)
