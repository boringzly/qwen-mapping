"""Publish only verified aggregate scores and sanitized training progress, without a web service."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time

from scripts.night import EVAL, atomic, check_result, checksum, parse, reference, require
from scripts.scene_experiment import FOLDERS, HASHES, ROOT as OLD

ROOT = Path("runs/adaptive-v1")
DEST = Path("runs/dashboard")
ACTIVE = ("replay", "adaptive")
HISTORY = ("equal", "deep", "native", "focus", "half", "fresh")
LABELS = {"equal": "全局基准", "deep": "视觉八层", "native": "原图融合", "focus": "局部加权",
          "half": "上轮混合", "fresh": "上轮全替换", "replay": "扩量原结构", "adaptive": "指令自适应",
          "before": "扩充前", "fixed": "补充 · 固定尺寸", "mixed": "补充 · 混合尺寸",
          "contour": "分割边界细化", "align": "局部时相匹配", "repeat": "七类 · 重复窗口", "diverse": "七类 · 更多窗口"}
STAGES = dict(waiting="等待启动", train="联合训练", scenes="新场景验证", pilot="子集验证",
              legacy="原三任务验证", change="全量变化验证", queries="同图换指令", stress="错位与小区域验证",
              seven="七类原问与改写", complete="已完成")


def progress(root, name, budget=3245):
    state = root/(name+".state")
    stage = (state.read_text().strip() if state.is_file() else "") or "waiting"
    value = 0
    log = root/name/"logging.jsonl"
    if log.exists():
        for raw in reversed(log.read_text(encoding="utf8").splitlines()):
            try:
                step, total = map(int, json.loads(raw)["global_step/max_steps"].split("/"))
            except (ValueError, KeyError):
                continue  # Last write may still be in progress.
            require(0 <= step <= total == budget, "Unexpected budget")
            value = step
            break
    return dict(stage="十类与改写验证" if stage == "new" else STAGES[stage], step=value, done=stage == "complete")


def checked(path, phase, weight):
    if not (path/"checked.json").exists():
        return None
    file = path/"result.json"
    digest = checksum(file)
    data = parse(file)
    stamp = parse(path/"checked.json")
    if phase == "scenes":
        m = data["metrics"]["segment/default"]
        require(stamp["sha256"] == digest and data["sha256"] == weight and data["manifest"] == HASHES["val"]
                and m["routed"] == m["n"] == 800 and data["threshold"] == .3
                and len(data["by_source"]) == 26, "Unverified scene results")
    else:
        require(stamp == dict(manifest=EVAL[phase][1], result=digest), "Unverified scores")
        require(check_result(phase, data) == check_result(phase, parse(reference(phase))), "Ground truth drift")
    return data


def collect(name, study=None):
    folder = study/name if study else (ROOT/name if name in ACTIVE else FOLDERS[name])
    row = {"id": name, "name": LABELS[name]}
    if not (folder/"checked.json").exists():
        return row
    sha = parse(folder/"checked.json")["sha256"]
    scene = checked((study or (ROOT if name in ACTIVE else OLD))/name/"scenes", "scenes", sha)
    if scene:
        classes = {key.split("/")[-1]: [v["n"], v["foreground_iou"]] for key, v in scene["by_source"].items()}
        row.update(scene=scene["metrics"]["segment/default"]["foreground_iou"],
                   edge=scene["spatial_diagnostics"]["segment/default"]["boundary_f1"], classes=classes,
                   macro=sum(c[1] for c in classes.values())/len(classes))
    legacy = checked((Path("runs/native-v1")/name if name in ("equal", "deep") else folder)/"legacy",
                     "legacy", sha)
    if legacy:
        metrics, diag = legacy["metrics"], legacy["spatial_diagnostics"]
        det, small = metrics["detect/default"], diag["detect/default"]
        require(small["small"] == 914, "Small cohort changed")
        row.update(seg=metrics["segment/default"]["foreground_iou"],
                   oldedge=diag["segment/default"]["boundary_f1"], crown=diag["segment/default/32"]["boundary_f1"],
                   oldcd=metrics["change/default"]["foreground_iou"], det=det["f1_at_50"],
                   precision=det["precision_at_50"], recall=det["recall_at_50"],
                   small=small["small_recall"], hits=small["small_hit"], fp=det["fp"])
    change = checked(folder/"change", "change", sha)
    if change:
        main = change["metrics"]["change/default"]
        row.update(cd=main["foreground_iou"], minor=change["change_by_area"]["cd/le_1pct"]["foreground_iou"],
                   falseArea=main["empty_false_pixel_rate"])
    if (folder/"query-check.json").exists():
        src = parse(folder/"query-check.json")["sources"]
        a, b = src["segment/3"], src["detect/22"]
        require(a["pairs"] == 400 and b["pairs"] == 176, "Wrong query pairs")
        row.update(query=a["matched"], swapped=a["swapped"], vehicle=b["matched"], other=b["swapped"])
    return row


def snapshot():
    state = {k: progress(ROOT, k) for k in ACTIVE}
    done = (all(s["done"] for s in state.values()) and (ROOT/"complete").exists()
            and (ROOT/"diagnostic.json").exists())
    rows = [collect(k) for k in (*HISTORY, *ACTIVE)]
    for row in rows:
        if row["id"] in HISTORY or done:
            require(all(k in row for k in ("scene", "seg", "small", "cd", "query")), "Incomplete run")
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    result = dict(updated=now, done=done, state=state, rows=rows,
                  labels=parse(Path("/data/blue17/classes03.json")))
    diagnostic = ROOT/"diagnostic.json"
    if diagnostic.is_file():
        d = parse(diagnostic)
        require(d["sha256"] == parse(ROOT/"adaptive/checked.json")["sha256"], "Diagnostic model drift")
        result["diagnostic"] = d["summary"]
    return result


def render(data):
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__RESULTS__", payload).replace("__STATE__", "done" if data["done"] else "live")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--watch", action="store_true")
    cli.add_argument("--out", type=Path, default=DEST)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    # Bound the watcher even when a training job fails.
    for i in range(480):
        data = snapshot()
        atomic(args.out/"index.html", render(data))
        print(data["updated"], data["state"], flush=True)
        if data["done"] or not args.watch:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
