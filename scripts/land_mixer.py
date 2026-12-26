"""Compare feature mixing, tilewise shifts and dense shifts, using original training masks."""
from contextlib import redirect_stdout
import copy
import fcntl
from io import StringIO
from itertools import combinations
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from qwen_rs.semantic_mixer import MAX_CELLS, MODES, SemanticMixer, sample_semantics
from scripts import land_sam_features as dense, land_trial, sam_land_predict as source
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT / "land-mixer"
ARMS = MODES
BATCH, EPOCHS, SEED, STEPS = dense.BATCH, dense.EPOCHS, dense.SEED, dense.STEPS


def guard():
    dense.guard()
    require(not (OUT / "stop").exists() and shutil.disk_usage(OUT).free > 300 * 1024**3, "Paused or low disk")


def build(name):
    return SemanticMixer(dense.build("dual"), name)


def plan():
    cfg = dense.plan()
    require(parse(dense.OUT / "plan.json") == cfg and checksum(dense.OUT / "plan.json") == source.PLAN
            and checksum(dense.OUT / "epoch.pt") == source.WEIGHTS
            and checksum(dense.OUT / "audit.json") == source.AUDIT, "Different dual reference")
    code = {k: checksum(Path(k)) for k in ("scripts/land_mixer.py", "scripts/sam_land_predict.py",
                                           "qwen_rs/semantic_mixer.py", "scripts/run_land_mixer.sh")}
    return dict(cfg, arms=list(ARMS), reference=source.AUDIT, labels="original", max_cells=MAX_CELLS,
                branch="dual", params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**cfg["code"], **code})


def status(stage, n, total, **extra):
    guard()
    write(OUT / "status.json", dict(stage=stage, n=n, total=total, plan=checksum(OUT / "plan.json"),
                                    train=DIGEST, val=SAT_SHA, **extra))
    print(stage, n, total, flush=True)


def initialize():
    # Same frozen encoders, edge initialization and zeroed SAM adapter as the original dual run.
    original = dense.initialize()[0]["dual"]
    first = SemanticMixer(original, ARMS[0]).to(memory_format=torch.channels_last)
    nets = {k: copy.deepcopy(first) for k in ARMS}
    for name, net in nets.items():
        net.mode = name
    opts = {k: torch.optim.AdamW(m.parameters(), lr=dense.LR, weight_decay=.01) for k, m in nets.items()}
    return nets, opts


@torch.no_grad()
def check_sampling(nets, batch):
    # Direction, border replication, subpixel interpolation and an exact identity control.
    ramp = torch.arange(32.).reshape(1, 1, 4, 8)
    flow = torch.zeros(1, 2, 4, 8)
    flow[:, 0] = .5
    flow[:, 1] = -1
    shifted = sample_semantics(ramp, flow)
    require(shifted[0, 0, 0, 0] == .5 and shifted[0, 0, 2, 7] == 15, "Incorrect xy order or border")
    field = torch.linspace(-5, 5, 64).view(1, 1, 1, 64).expand(1, 2, 64, 64)
    for mode, model in nets.items():
        offset = model.displacement(field)
        require(offset.abs().max() <= MAX_CELLS and
                (offset.std() > .1 if mode == "mix_local" else offset.std() < 1e-6), "Wrong shift mode")
    x, z, q, _, s = batch
    inputs = (x[:1], z[:1].float(), q[:1].float().contiguous(memory_format=torch.channels_last),
              s[:1].float().contiguous(memory_format=torch.channels_last))
    ref = nets[ARMS[0]].dual.eval()(*inputs)
    for model in nets.values():
        torch.testing.assert_close(model.eval()(*inputs), ref, rtol=0, atol=0)
        model.train()


def train(rows, cfg, smoke=False):
    require(len(rows) == 9100 and all(r["split"] == "train" for r in rows), "Wrong training data")
    nets, opts = initialize()
    index = dense.fusion.index(rows)
    features, binding = dense.sealed(rows)
    require(binding == parse(dense.OUT / "audit.json")["cache"], "Different training features")
    path, freeze = OUT / "epoch.pt", OUT / "inference.json"
    start = 0
    if not smoke and freeze.exists():
        require(parse(freeze) == dict(weights=checksum(path), plan=checksum(OUT / "plan.json")), "Frozen model changed")
    if not smoke and path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        start = state["epoch"]
        require(state["plan"] == cfg and state["cache"] == binding and 1 <= start <= EPOCHS
                and (not freeze.exists() or start == EPOCHS), "Invalid checkpoint")
        for k in ARMS:
            nets[k].load_state_dict(state["models"][k], strict=True)
            opts[k].load_state_dict(state["opts"][k])
    with serial_adam():
        for ep in range(start, EPOCHS):
            order = np.random.default_rng(SEED + ep).permutation(len(rows))
            ds = dense.Inputs(rows, index, order[:2*BATCH] if smoke else order, features)
            batches = DataLoader(ds, batch_size=BATCH, num_workers=0 if smoke else 3)
            require(len(batches) == (2 if smoke else STEPS // EPOCHS), "Wrong number of steps")
            for i, batch in enumerate(batches):
                guard()
                step = ep * len(batches) + i + 1
                if smoke and not i:
                    check_sampling(nets, batch)
                losses = dense.update(nets, opts, batch, step)
                if smoke:
                    print("Training-only test", step, losses, flush=True)
                elif step == 1 or step % 50 == 0 or i + 1 == len(batches):
                    status("train", step, STEPS, loss=losses)
            if smoke:
                for k, model in nets.items():
                    head = model.mix[-1].weight
                    require(head[:32].abs().sum() > 0 and (head[32:].abs().sum() > 0).item() == (k != "mix_fixed")
                            and all(float(s["step"]) == 2 for s in opts[k].state.values()), "Wrong gradient path")
                return
            temp = OUT / "epoch.tmp"
            torch.save(dict(plan=cfg, cache=binding, epoch=ep+1, models={k:m.state_dict() for k,m in nets.items()},
                            opts={k:o.state_dict() for k,o in opts.items()}), temp)
            temp.replace(path)
    if not freeze.exists():
        write(freeze, dict(weights=checksum(path), plan=checksum(OUT / "plan.json")))
    return nets


def audit(root, rows, dest):
    torch.set_num_threads(2)
    old, prior = checked(dense, dense.build, dense.STEPS, source.PLAN)
    new, arms = checked(sys.modules[__name__], build, STEPS, checksum(OUT / "plan.json"))
    cache = dense.sealed(training("land"))[1]
    require(torch.load(OUT / "epoch.pt", map_location="cpu", weights_only=True)["cache"] == cache,
            "Different training cache")

    def maps(tile):
        guard()
        return dict(dual=old(tile)["dual"], **new(tile))

    controls = dict(dual=prior["dual"], **arms)
    pairs = list(combinations(["tiles", *controls], 2))
    report = compare_maps(OUT, root, rows, controls, maps, pairs)
    require(report["rows"]["dual"] == parse(dense.OUT / "audit.json")["rows"]["dual"]
            and len(report["effects"]) == len(pairs), "Changed comparison")
    report.update(reference=source.AUDIT, plan=checksum(OUT / "plan.json"), cache=cache)
    gallery(rows, new, ARMS, report, dest / "private-gallery.json")
    report["gallery"] = checksum(dest / "private-gallery.json")
    write(dest / "audit.json", report)


def main(task):
    torch.set_num_threads(dense.cache.THREADS)
    require(__debug__ and task in ("prepare", "run", "check"), "Unknown action")
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rows = training("land")
        root, val = validation("land", rows)
        require(set(map(key, rows)).isdisjoint(map(key, val)), "Tile overlap")
        cfg, path = plan(), OUT / "plan.json"
        if task == "prepare" and not path.exists():
            write(path, cfg)
        require(parse(path) == cfg, "Different plan")
        print("Plan", checksum(path), cfg["params"], flush=True)
        fixture = dict(plan=checksum(path), n=2*BATCH)
        if task == "prepare" and not (OUT / "smoke.json").exists():
            train(rows, cfg, smoke=True)
            write(OUT / "smoke.json", fixture)
        require(parse(OUT / "smoke.json") == fixture, "Missing training-only smoke")
        if task == "run" and not (OUT / "audit.json").exists():
            if not (OUT / "status.json").exists() or parse(OUT / "status.json")["stage"] != "complete":
                nets = train(rows, cfg)
                land_trial.evaluate(nets, root, val, OUT, dense.Forecast(nets, root), guard, status)
            audit(root, val, OUT)
        if task == "check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root, val, Path(tmp))
                for name in ("private-gallery.json", "audit.json"):
                    require(checksum(Path(tmp) / name) == checksum(OUT / name), "Different replay")
            print("Replayed", checksum(OUT / "audit.json"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
