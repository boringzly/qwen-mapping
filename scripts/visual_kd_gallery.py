"""Replay six transitions of p_visual_kd with the real auto-compact command, privately."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from qwen_rs.temporal_review import choices, select
from scripts import vision_routes as routes, temporal_audit as temporal, compact_change_predict as runtime
from scripts.change_expert import count
from scripts.check_auto_experts import read_mask
from scripts.decision_gallery import errors
from scripts.map_data import ROOT, CD, CD_SHA, key, rgb, target, write
from scripts.night import checksum, parse, require
from scripts.sam_panel import url

OUT = ROOT/"visual-kd-gallery"
JOB = "p_visual_kd"
SOURCE = "fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59"
CHECKPOINT = routes.trial.map_joint.ROOT/JOB/"final"
FILES = (*runtime.FILES, "result.json")


def strata(q, z):
    """Classify outcomes after all decisions. The two half-IoU strata can overlap hits or misses."""
    require(q.ndim == 2 and q.shape == z.shape and q.shape[1] == 5 and
            np.array_equal(q[:, 3:], z[:, 3:]), "Unpaired outcomes")
    p, n = q[:, 3:].T
    for v in q, z:
        require((v >= 0).all() and (v[:, 0]+v[:, 2] == p).all()
                and (v[:, :3].sum(1) <= n).all(), "Invalid counts")
    small = (p > 0) & (100*p <= n)
    missed = small & (q[:, 0] > 0) & (z[:, 0] == 0)
    qa, za = (v[:, 0] >= v[:, 1]+v[:, 2] for v in (q, z))
    return dict(recovered=small & (q[:, 0] == 0) & (z[:, 0] > 0),
                cleared=missed & (z[:, 1] == 0), displaced=missed & (z[:, 1] > 0),
                half_gain=small & ~qa & za, half_loss=small & qa & ~za,
                empty_fixed=(p == 0) & (q[:, 1] > 0) & (z[:, 1] == 0))


def cohort():
    folder = routes.OUT/"visual_kd"
    report = parse(folder/"audit.json")
    require(checksum(folder/"audit.json") == SOURCE and report["plan"] == checksum(folder/"plan.json")
            and parse(folder/"checked.json") == dict(sha=SOURCE, plan=report["plan"])
            and parse(folder/"plan.json") == routes.plan("visual_kd"), "Unverified deployment")
    ref = report["rows"][JOB]
    parent = routes.trial.OUT/(JOB+".json")
    base = parse(parent)["rows"][JOB]
    require(checksum(parent) == report["sources"][JOB] and
            checksum(CHECKPOINT/"rs.safetensors") == base["weights"] == ref["weights"] and
            checksum(CHECKPOINT.parent/"change/review.jsonl") == base["records"], "Different model")
    rows = temporal.panel()
    pairs = temporal.read_pairs(rows, {k:temporal.SOURCE[k] for k in ("inference", "validation")})
    cases = routes.counts_by_id(CHECKPOINT.parent)
    q = np.asarray([cases[r["id"]] for r in rows], np.int64)
    j, m = pairs["joint"], pairs["match"]
    z, hist = routes.route(q, j, m)
    branches = choices(*(v[:, :2].sum(1) for v in (q, j, m)), q[:, 4])["compact"]
    require(routes.trial.change(q) == base["change"] and routes.trial.change(z) == ref["change"]
            and hist == ref["routes"] and np.array_equal(z, np.stack((q, j, m), 1)[np.arange(len(q)), branches]),
            "Different frozen decisions")
    groups = strata(q, z)
    effect = ref["vs_qwen"]
    require(groups["recovered"].sum() == effect["transition"]["gain"][0]
            and groups["cleared"].sum()+groups["displaced"].sum() == effect["transition"]["loss"][0]
            and groups["empty_fixed"].sum() == effect["empty"]["removed"]
            and groups["half_gain"].sum()-groups["half_loss"].sum() ==
            ref["change"]["areas"]["small"]["half"]-base["change"]["areas"]["small"]["half"],
            "Different transitions")
    available = np.ones(len(rows), bool)
    examples = {}
    for k, which in groups.items():
        idx = np.flatnonzero(which & available)
        require(len(idx), "Missing transition "+k)
        i = int(idx[0])
        available[i] = False
        examples[k] = (rows[i], np.stack((q[i], j[i], m[i])), int(branches[i]), int(which.sum()))
    return examples, ref["weights"]


def infer(k, row, plan):
    routes.guard(OUT)
    p = OUT/k
    if (p/"sealed.json").exists():
        return
    require(not p.exists(), "Incomplete sample")
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)/"sample"
        cmd = [sys.executable, "mapping.py", "predict", "--checkpoint", str(CHECKPOINT), "--prompt",
               row["instruction"], "--threshold", "0.3", "--experts", "auto-compact", "--images",
               *[str(CD/f) for f in row["images"]], "--out", str(folder)]
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if proc.returncode:
            trace = proc.stderr.decode(errors="replace").strip().splitlines()
            raise RuntimeError("Failed "+k+": "+(trace[-1].split(":")[0] if trace else "unknown"))
        write(folder/"sealed.json", dict(plan=plan, tile=key(row), files={f:checksum(folder/f) for f in FILES}))
        folder.rename(p)
    print("Sealed", k, flush=True)


def inspect(k, row, original, branch, total, plan):
    p = OUT/k
    require(parse(p/"sealed.json") == dict(plan=plan, tile=key(row), files={f:checksum(p/f) for f in FILES}),
            "Different CLI files")
    result = parse(p/"result.json")
    info = result["experts"]
    masks = [read_mask(p, name) for name in runtime.FILES]
    selected, chosen = select("compact", *masks)
    require(result["task"] == "change" and result["prompt"] == row["instruction"]
            and info["route"] == "temporal-compact" and info["requested"] == "auto-compact"
            and info["threshold"] == .5 and info["selected"] == runtime.FILES[chosen]
            and np.array_equal(selected, masks[chosen]), "Wrong CLI routing")
    y = target(CD, row)
    counts = np.array([count(x, y) for x in masks])
    require(np.array_equal(counts[1:], original[1:]) and np.array_equal(counts[:, 3:], original[:, 3:]),
            "Different expert or target")
    return dict(kind=k, total=total, side=y.shape[0], prompt=row["instruction"], images=list(map(url, rgb(CD,row))),
                truth=url(y*255), masks=[url(masks[0]*np.uint8(255)), url(selected*np.uint8(255))],
                errors=[errors(masks[0], y), errors(selected, y)], chosen=chosen, branch=branch,
                counts=counts[[0, chosen]].tolist(), frozen=original[[0, branch]].tolist(),
                same_outcome=bool(strata(counts[0:1], counts[[chosen]])[k][0]))


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("run", "check"), "CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        routes.guard(OUT)
        examples, weights = cohort()
        files = ("scripts/visual_kd_gallery.py", "scripts/vision_routes.py", "scripts/compact_change_predict.py",
                 "scripts/expert_predict.py", "mapping.py", "qwen_rs/temporal_review.py", "qwen_rs/runtime.py")
        cfg = dict(model=JOB, source=SOURCE, val=CD_SHA, weights=weights, examples=list(examples),
                   code={f:checksum(Path(f)) for f in files})
        path = OUT/"plan.json"
        if action == "run" and not path.exists():
            write(path, cfg)
        require(parse(path) == cfg, "Plan changed")
        plan = checksum(path)
        print("Plan", plan, {k:v[-1] for k,v in examples.items()}, flush=True)
        if action == "run":
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(infer, k, v[0], plan) for k,v in examples.items()]
                for f in futures:
                    f.result()
        items = [inspect(k, *v, plan) for k,v in examples.items()]
        gallery = dict(plan=plan, base=SOURCE, weights=weights, items=items)
        path = OUT/"private-gallery.json"
        if action == "run" and not path.exists():
            write(path, gallery)
        require(parse(path) == gallery, "Gallery changed")
        stamp = dict(plan=plan, sha=checksum(path))
        if action == "check":
            write(OUT/"checked.json", stamp)
        print(action, stamp["sha"], [(v["kind"], v["side"], v["same_outcome"], v["counts"] == v["frozen"],
                                      v["chosen"] == v["branch"]) for v in items], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
