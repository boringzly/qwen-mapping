"""Test one tile classifier as signed evidence for the frozen SAM/Qwen/FLUX class map."""
from collections import defaultdict
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from itertools import combinations
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.land_presence import ARMS, Presence, corrections, present
from scripts import land_context as base, land_registration as reg
from scripts import land_sam_features as dense, land_trial, centered_land_predict as centered
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, LABELS, key, training, validation, target, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-presence"
PARENT, REFERENCE = base.PARENT, base.REFERENCE
BATCH, EPOCHS, STEPS = reg.BATCH, reg.EPOCHS, reg.STEPS
N, LR = 9100, .001


def guard():
    base.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(arm):
    require(arm in ARMS, "Unknown correction")
    return Presence().to(memory_format=torch.channels_last)


def plan():
    cfg = reg.plan()
    require(cfg == parse(reg.OUT/"plan.json") and checksum(reg.OUT/"plan.json") == PARENT and
            checksum(reg.OUT/"audit.json") == REFERENCE and checksum(reg.OUT/"epoch.pt") == centered.WEIGHTS,
            "Changed segmentation model")
    files = ("scripts/land_presence.py", "scripts/run_land_presence.sh", "qwen_rs/land_presence.py",
             "scripts/land_context.py", "scripts/centered_land_predict.py", "scripts/land_detail_audit.py",
             "scripts/cpu_adam.py", "scripts/aligned_audit.py")
    return dict(train=DIGEST, val=SAT_SHA, n=N, arms=list(ARMS), parent=PARENT, reference=REFERENCE,
                source=centered.WEIGHTS, frozen="to_center", shared=True, batch=BATCH, epochs=EPOCHS,
                steps=STEPS, seed=reg.SEED, lr=LR, threads=dense.cache.THREADS,
                primary="presence_both - to_center", loss="BCE on unshifted train class presence",
                correction="tanh((logits - logit(train frequency))/2), negative / positive / both",
                params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**cfg["code"], **{f:checksum(Path(f)) for f in files}})


def initialize():
    torch.manual_seed(reg.SEED)
    net = build(ARMS[0])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01)
    # Share one state in memory and in the multi-arm checkpoint, with only one optimizer update.
    return dict.fromkeys(ARMS, net), dict.fromkeys(ARMS, opt)


def status(stage, n, total, **kw):
    guard()
    write(OUT/"status.json", dict(stage=stage, n=n, total=total, plan=checksum(OUT/"plan.json"),
                                   train=DIGEST, val=SAT_SHA, **kw))
    print(stage, n, total, flush=True)


@torch.inference_mode()
def decode(frozen, net, x, z, q, s):
    logits = frozen(x, z, q, s)
    require(logits.shape == (1, 11, 256, 256) and torch.isfinite(logits).all(), "Invalid segmentation")
    bias = corrections(net(q, s, z), net.counts, N)
    return {k:F.interpolate(logits + delta, (512, 512), mode="bilinear", align_corners=False
                            )[0].argmax(0).byte().numpy() for k, delta in bias.items()}


class Forecast(base.Forecast):
    def __call__(self, images):
        return decode(self.frozen, self.nets[ARMS[0]], *self.features(images))


def check_pilot(net, state, batch):
    require(all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()), "No gradient")
    x, z, q, _, s = [v[:1].float() for v in batch]
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"test.pt"
        torch.save(state, path)
        models, opts = initialize()
        require(base.load_state(path, models, opts, state["plan"], state["cache"]) == (1, 2), "Reload failed")
        other = models[ARMS[0]]
        torch.testing.assert_close(net.state_dict(), other.state_dict(), rtol=0, atol=0)
        frozen = centered.load_model()
        require(not any(p.requires_grad for p in frozen.parameters()), "Unfrozen model")
        # A two-batch pilot may contain no positives for a label. Use a neutral dummy prior only here.
        for m in (net, other):
            m.counts.fill_(N//2)
            m.eval()
        a, b = [decode(frozen, m, x, z, q, s) for m in (net, other)]
        require(all(a[k].shape == (512, 512) and np.array_equal(a[k], b[k]) for k in ARMS), "Reload mismatch")


def train(rows, cfg, smoke=False):
    features, binding = dense.sealed(rows)
    index = dense.fusion.index(rows)
    require(binding == parse(dense.OUT/"audit.json")["cache"] and len(rows) == N and
            all(r["split"] == "train" for r in rows), "Wrong training features")
    nets, opts = initialize()
    net, opt = nets[ARMS[0]], opts[ARMS[0]]
    path, marker = OUT/"epoch.pt", OUT/"inference.json"
    first = 0
    if marker.exists():
        require(not smoke and parse(marker) == dict(weights=checksum(path), plan=checksum(OUT/"plan.json")),
                "Changed inference model")
    if path.exists():
        first, done = base.load_state(path, nets, opts, cfg, binding)
        require(not smoke and 1 <= first <= EPOCHS and done == first*(STEPS//EPOCHS)
                and (first == EPOCHS or not marker.exists()), "Different step count")
    with serial_adam():
        for ep in range(first, EPOCHS):
            order = np.random.default_rng(cfg["seed"]+ep).permutation(N)
            ds = dense.Inputs(rows, index, order[:2*BATCH] if smoke else order, features)
            loader = DataLoader(ds, batch_size=BATCH, num_workers=0 if smoke else 3)
            require(len(loader) == (2 if smoke else STEPS//EPOCHS), "Wrong number of batches")
            counts = torch.zeros_like(net.counts)
            for i, batch in enumerate(loader):
                guard()
                _, z, q, y, s = batch
                step = ep*len(loader)+i+1
                labels = present(y)
                counts += labels.long().sum(0)
                opt.param_groups[0]["lr"] = LR*min(1., step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                opt.zero_grad(set_to_none=True)
                logits = net(q.float(), s.float(), z.float())
                obj = F.binary_cross_entropy_with_logits(logits, labels)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if not smoke and (step == 1 or step % 50 == 0 or i+1 == len(loader)):
                    status("train", step, STEPS, loss=float(obj.detach()))
            if ep == 0:
                net.counts.copy_(counts)
            if not smoke:
                require(torch.equal(net.counts, counts) and ((counts > 0) & (counts < N)).all(),
                        "Missing label variation or changed priors")
            state = dict(plan=cfg, cache=binding, epoch=ep+1, steps=step,
                         models=dict.fromkeys(ARMS, net.state_dict()), opts=dict.fromkeys(ARMS, opt.state_dict()))
            if smoke:
                check_pilot(net, state, batch)
                return
            tmp = path.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(path)
    if not marker.exists():
        write(marker, dict(plan=checksum(OUT/"plan.json"), weights=checksum(path)))
    return nets


def omissions(pred, truth, label):
    """Only valid pixels count. A misplaced prediction is distinct from a missing class."""
    gold = int((truth == label).sum())
    found = int(((pred == label) & (truth != 255)).sum())
    return (int(gold > 0 and not found), gold if not found else 0,
            int(found > 0 and not gold), found if not gold else 0)


def audit(root, rows, dest):
    torch.set_num_threads(2)
    old, prior = checked(reg, reg.build, STEPS, PARENT)
    new, arms = checked(sys.modules[__name__], build, STEPS, checksum(OUT/"plan.json"))
    cache = dense.sealed(training("land"))[1]
    state = torch.load(OUT/"epoch.pt", map_location="cpu", weights_only=True)
    counts = state["models"][ARMS[0]]["counts"]
    require(state["cache"] == cache and ((counts > 0) & (counts < N)).all() and
            all(state[k][a] is state[k][ARMS[0]] for k in ("models", "opts") for a in ARMS),
            "Different training state")
    paired = defaultdict(list)
    for r in rows:
        paired[key(r)].append(r)
    totals = {a:np.zeros((11, 4), np.int64) for a in ("to_center", *ARMS)}

    def maps(tile):
        guard()
        pred = dict(new(tile), to_center=old(tile)["to_center"])
        y = target(root, paired[tile][0])
        for row in paired[tile]:
            k = row["foreground"]
            for a, p in pred.items():
                totals[a][k] += omissions(p, y, k)
        return pred

    pairs = list(combinations(["tiles", "to_center", *ARMS], 2))
    report = compare_maps(OUT, root, rows, {"to_center":prior["to_center"], **arms}, maps, pairs)
    require(report["rows"]["to_center"] == parse(reg.OUT/"audit.json")["rows"]["to_center"]
            and len(report["effects"]) == len(pairs) == 10, "Changed control")
    omissions_by_arm = {}
    for a, values in totals.items():
        omissions_by_arm[a] = {}
        for i, label in enumerate(LABELS[1:], 1):
            c = report["rows"][a]["counts"][label]
            missed, pixels, blank, fp = values[i].tolist()
            require(c["n"] == 100 and c["empty"] == 20 and missed <= 80 and pixels <= c["fn"]
                    and blank <= 20 and fp == c["empty_fp"], "Inconsistent whole-tile errors")
            omissions_by_arm[a][label] = dict(missed=missed, pixels=pixels, blank=blank, fp=fp)
    report.update(reference=REFERENCE, cache=cache, counts=counts.tolist(), omissions=omissions_by_arm,
                  plan=checksum(OUT/"plan.json"))
    gallery(rows, new, ARMS, report, dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json", report)


def main(task):
    torch.set_num_threads(dense.cache.THREADS)
    require(__debug__ and task in ("prepare","run","check") and not torch.cuda.is_available(),"CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rows = training("land")
        cfg,path = plan(),OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg, "Changed plan")
        print("Plan",checksum(path),cfg["params"],flush=True)
        fixture = dict(plan=checksum(path), n=2*BATCH)
        if task=="prepare" and not (OUT/"smoke.json").exists():
            train(rows,cfg,smoke=True)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture, "Missing training-only smoke")
        if task=="prepare":
            return
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Tile overlap")
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                nets = train(rows,cfg)
                land_trial.evaluate(nets,root,val,OUT,Forecast(nets,root),guard,status)
            audit(root,val,OUT)
        if task=="check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name), "Replay differs")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
