"""Paired four-run comparisons of dual supervision, at fixed low and high vision LRs."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import vision_routes as routes, transfer_audit as trial, temporal_audit as temporal
from scripts.map_data import DIGEST, CD_SHA, SAT_SHA, ROOT, write
from scripts.night import checksum, parse, require
from scripts.scale_change_audit import counts_by_id

OUT = ROOT/"vision-interaction"
REPEATS = 2000
# Column order within each architecture: low, low+teacher, high, high+teacher.
DESIGN = {
    "p": ["adapt", "p_both", "p_vision", "p_visual_kd"],
    "q": ["adapt_query", "q_both", "q_vision", "q_visual_kd"],
}
SOURCES = {
    "p_both": "bc1ca1ddcf23ced3b0e37491c936d79f174d2f858e556444af1ed1e7707338a5",
    "q_both": "eec799c675809ce892890df4ecec44ebcebf856dff08407c8779b14411d98004",
    "p_vision": "20fc0c930edf4ae161249c15e0dc9452d63f75e155bd303f69f22e0715280520",
    "q_vision": "880e2a1c80cce2544273085fd1e72a55476a57a1d11ce73d2e3aedbf993fb82b",
    "p_visual_kd": "b7937b42e863777cc0ebed2a7acaf0a56d50665529b1a83861055e015a660894",
    "q_visual_kd": "011ab6f121a9355db8ddadaee96781d30fa27a4da620e101445b96a8b12f0558",
}


def contrasts(values):
    """Full data first, then one row per common bootstrap draw. Units are percentage points."""
    x = np.asarray(values, dtype=float)
    require(x.ndim == 2 and x.shape[1] == 4 and len(x) > 1 and np.isfinite(x).all()
            and ((x >= 0) & (x <= 1)).all(), "Need four paired scores")
    low, high = 100*(x[:, 1]-x[:, 0]), 100*(x[:, 3]-x[:, 2])
    return {k:[float(v[0]), *np.percentile(v[1:], [2.5, 97.5]).tolist()]
            for k, v in (("low", low), ("high", high), ("interaction", high-low))}


def land(groups, jobs, labels, repeats=REPEATS):
    ids = sorted(groups[jobs[0]])
    require(len(ids) > 1 and len(set(jobs)) == 4 and all(sorted(groups[j]) == ids for j in jobs),
            "Spatial groups differ")
    counts = np.asarray([[[groups[j][g].get(k, [0]*7) for k in labels] for j in jobs]
                         for g in ids], np.float64)
    require((counts >= 0).all() and all(np.all(v == v[:, :1, :]) for v in
            (counts[..., 0]+counts[..., 2], counts[..., 6])), "Class truth changed")
    n = len(ids)
    draw = np.random.default_rng(42).multinomial(n, [1/n]*n, size=repeats)
    sums = np.tensordot(np.vstack((np.ones(n), draw)), counts, axes=1)
    t, f, m, ph, p, gh, g = np.moveaxis(sums, -1, 0)
    ok = ((t+m > 0) & (g > 0)).all(axis=(1, 2))
    require(ok[0] and ok[1:].sum() >= repeats/2, "Too few complete draws")
    iou = t/np.maximum(1, t+f+m)
    prec, rec = ph/np.maximum(1, p), gh/np.maximum(1, g)
    edge = 2*prec*rec/np.maximum(1e-12, prec+rec)
    return dict(macro=contrasts(iou[ok].mean(2)), edge=contrasts(edge[ok].mean(2)), draws=int(ok[1:].sum()))


def by_pair(data, repeats=REPEATS):
    """Draw validation pairs together, recompute ratios of totals, then subtract effects."""
    x = np.asarray(data)
    require(x.ndim == 3 and x.shape[1:] == (4, 5) and len(x) and (x >= 0).all()
            and (x[:, :, 3:] == x[:, :1, 3:]).all() and (x[:, :, 0]+x[:, :, 2] == x[:, :, 3]).all()
            and (x[:, :, :3].sum(2) <= x[:, :, 4]).all(), "Unmatched change pairs")
    totals = np.concatenate((x[:, :, 0], x[:, :, :3].sum(2)), axis=1).astype(float)
    sums = [totals.sum(0, keepdims=True)]
    rng = np.random.default_rng(42)
    for first in range(0, repeats, 32):
        indices = rng.integers(0, len(x), size=(min(32, repeats-first), len(x)))
        w = np.stack([np.bincount(row, minlength=len(x)) for row in indices])
        sums.append(w @ totals)
    z = np.concatenate(sums)
    return contrasts(z[:, :4]/np.maximum(1, z[:, 4:]))


def plan():
    routes.guard(OUT)
    require(routes.plan("visual_kd")["sources"] | routes.plan("vision")["sources"] == SOURCES,
            "Changed teacher comparisons")
    paths = ("scripts/vision_interaction.py", "scripts/vision_routes.py", "scripts/temporal_audit.py",
             "scripts/transfer_audit.py", "scripts/scale_change_audit.py", "scripts/extension_scores.py",
             "qwen_rs/temporal_review.py", "qwen_rs/temporal_selection.py")
    return dict(train=DIGEST, val=CD_SHA, sat=SAT_SHA, sources=SOURCES, design=DESIGN, policy=routes.REF,
                seed=42, repeats=REPEATS, n=22248, groups=79, code={p:checksum(Path(p)) for p in paths})


def evaluate(cfg):
    panel = temporal.panel()
    experts = temporal.read_pairs(panel, {k:temporal.SOURCE[k] for k in ("inference", "validation")})
    ids = [r["id"] for r in panel]
    result = {}
    for decoder, jobs in DESIGN.items():
        seg = {v:{} for v in trial.VIEWS}
        orig, compact, records = [], [], {}
        for job in jobs[1:]:
            ref = parse(trial.OUT/(job+".json"))
            require(ref["base"] == jobs[0] and ref["job"] == job and ref["steps"] == 6792
                    and tuple(ref[k] for k in ("base", "teacher", "weight", "vision_lr")) ==
                    trial.map_joint.JOBS[job] and ref["train"] == DIGEST and ref["cd"] == CD_SHA
                    and ref["sat"] == SAT_SHA, "Changed design")
            require(records.setdefault(jobs[0], ref["rows"][jobs[0]]) == ref["rows"][jobs[0]],
                    "Different base")
            records[job] = ref["rows"][job]
        for job in jobs:
            routes.guard(OUT)
            root = trial.scale.ROOT if job == jobs[0] else trial.map_joint.ROOT
            r = records[job]
            for view in trial.VIEWS:
                path = root/"scores"/job/(view+".json")
                require(checksum(path) == r["results"][view], "Changed class records")
                _, groups, _ = trial.masks(parse(path), trial.LABELS["satellite"])
                require(len(groups) == 79, "Wrong group count")
                seg[view][job] = groups
            require(checksum(root/job/"change"/"review.jsonl") == r["records"], "Changed change records")
            data = counts_by_id(root/job)
            q = np.asarray([data[k] for k in ids], np.int64)
            require(trial.change(q) == r["change"], "Different change results")
            orig.append(q)
            compact.append(routes.route(q, experts["joint"], experts["match"])[0])
        stats = {v:land(g, jobs, trial.FOCUS) for v, g in seg.items()}
        for mode, stack in (("single", orig), ("compact", compact)):
            x = np.stack(stack, 1)
            p, n = x[:, 0, 3:].T
            small = (p > 0) & (100*p <= n)
            require(small.sum() == 3964, "Wrong small subset")
            stats[mode] = dict(all=by_pair(x), small=by_pair(x[small]),
                               large=by_pair(x[100*p > n]), scores={j:trial.change(v) for j, v in zip(jobs, stack)})
        for k in ("satellite", "satellite_alt", "single"):
            fields = ("all", "small", "large") if k == "single" else ("macro", "edge")
            source = parse(trial.OUT/(jobs[1]+".json"))["effects"]["change" if k == "single" else k]
            for field in fields:
                require(np.allclose(stats[k][field]["low"], source[field], rtol=0, atol=1e-9),
                        "Prior paired interval did not reproduce")
        result[decoder] = stats
        print("Verified", decoder, flush=True)
    return dict(plan=checksum(OUT/"plan.json"), rows=result, **cfg)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare", "score", "check"), "CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path, audit = OUT/"plan.json", OUT/"audit.json"
        cfg = plan()
        if action == "prepare" and not path.exists():
            write(path, cfg)
        require(parse(path) == cfg, "Plan changed")
        print("Plan", checksum(path), flush=True)
        if action == "prepare":
            return
        report = evaluate(cfg)
        if action == "score" and not audit.exists():
            write(audit, report)
        require(report == parse(audit) and cfg == plan(), "Replay mismatch")
        if action == "check":
            write(OUT/"checked.json", dict(sha=checksum(audit), plan=report["plan"]))
        print(action, checksum(audit), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
