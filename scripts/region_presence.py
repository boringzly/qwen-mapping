"""Compare image-wide and regional evidence on the same frozen high-resolution decoder."""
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

from qwen_rs.land_presence import corrections
from qwen_rs.region_presence import ARMS, GRID, RegionalPresence, adjust, targets
from scripts import land_presence as prior, land_contrast as lines
from scripts import land_context as base, land_registration as reg
from scripts import land_sam_features as dense, land_trial, centered_land_predict as centered
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, LABELS, key, training, validation, target, write
from scripts.night import checksum, parse, require


OUT = ROOT/"region-presence"
BATCH, EPOCHS, STEPS = reg.BATCH, reg.EPOCHS, reg.STEPS
N, LR = 9100, .001


def guard():
    prior.guard()
    lines.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(arm):
    require(arm in ARMS, "Unknown correction")
    return RegionalPresence().to(memory_format=torch.channels_last)


REFERENCE = "83f47f44adf11b4a12e74d8c632a0147b3214c915bdc7ee53ae04c001d466275"
PARENT = "0e9ddbecb4db163e6f2e04c1f169d6878ca1fbffb62b825af2713b680ba6c51e"
TILE = "675129101a65b163624e1fadd5aa2b01fdbac69baae0a6d6be3ce8e38aa2ffef"
BASE = "line_pair"


def plan():
    cfg = prior.plan()
    for module, config, expected, digest, proof in (
            (lines, lines.plan(), PARENT, REFERENCE, "f5da427e9a288615ce1828cb4bf89298e31901795d1f8f95e5820c43ba816eff"),
            (prior, cfg, "8a0d8db235e35ab78aa09f1cdc9f1fa74a7893e20feebef656e840daa1c1c595", TILE,
             "bddaaf318d9acafcb848b887958a7eef554c54e73987a587174632b20c61f8aa")):
        path = module.OUT
        require(parse(path/"plan.json") == config and checksum(path/"plan.json") == expected and
                checksum(path/"audit.json") == digest and checksum(path/"verified.sha256") == proof and
                checksum(path/"epoch.pt") == parse(path/"audit.json")["weights"], "Unverified base model")
    files = ("scripts/region_presence.py", "scripts/run_region_presence.sh", "qwen_rs/region_presence.py")
    return dict(cfg, arms=list(ARMS), reference=REFERENCE, parent=PARENT, presence=TILE, frozen=BASE,
                primary="support_local - support_tile", loss="BCE over valid 128x128 training regions",
                grid=GRID, correction="prior centered, tile / local / arithmetic mean, added at native resolution",
                code={**cfg["code"], **lines.plan()["code"], **{f:checksum(Path(f)) for f in files}})


def fixed_models():
    nets = []
    for study, arm in ((lines, BASE), (prior, "presence_both")):
        state = torch.load(study.OUT/"epoch.pt", map_location="cpu", weights_only=True)
        require(state["steps"] == STEPS and state["epoch"] == EPOCHS, "Incomplete base model")
        m = study.build(arm).to(memory_format=torch.channels_last)
        m.load_state_dict(state["models"][arm], strict=True)
        nets.append(m.requires_grad_(False).eval())
    return nets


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
def decode(frozen, pair, net, x, z, q, s):
    line, tile = pair
    logits = line(frozen(x, z, q, s), x)
    bias = corrections(tile(q, s, z), tile.counts, N)["presence_both"]
    controls = logits[0].argmax(0).byte().numpy()
    variants = adjust(logits, bias, net(q, s, z), net.counts, int(net.regions))
    return controls, {k:v[0].argmax(0).byte().numpy() for k, v in variants.items()}


class Forecast(base.Forecast):
    def __init__(self, nets, root):
        super().__init__(nets, root)
        self.pair = fixed_models()
        self.saved, _ = checked(lines, lines.build, STEPS, PARENT)

    def __call__(self, images):
        control, maps = decode(self.frozen, self.pair, self.nets[ARMS[0]], *self.features(images))
        require(np.array_equal(control, self.saved(key(dict(images=images)))[BASE]), "Native replay differs")
        return maps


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
            m.counts.fill_(8)
            m.regions.fill_(16)
            m.eval()
        pair = fixed_models()
        require(all(not p.requires_grad for v in pair for p in v.parameters()), "Unfrozen presence or line model")
        a, b = [decode(frozen, pair, m, x, z, q, s)[1] for m in (net, other)]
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
            regions = 0
            for i, batch in enumerate(loader):
                guard()
                _, z, q, y, s = batch
                step = ep*len(loader)+i+1
                labels, valid = targets(y)
                regions += int(valid.sum())
                counts += labels[valid].long().sum(0)
                opt.param_groups[0]["lr"] = LR*min(1., step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                opt.zero_grad(set_to_none=True)
                logits = net(q.float(), s.float(), z.float())
                obj = F.binary_cross_entropy_with_logits(logits[valid], labels[valid])
                obj.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if not smoke and (step == 1 or step % 50 == 0 or i+1 == len(loader)):
                    status("train", step, STEPS, loss=float(obj.detach()))
            if ep == 0:
                net.counts.copy_(counts)
                net.regions.fill_(regions)
            if not smoke:
                require(torch.equal(net.counts, counts) and ((counts > 0) & (counts < regions)).all()
                        and int(net.regions) == regions and N <= regions <= N*GRID**2,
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


def audit(root, rows, dest):
    torch.set_num_threads(2)
    old, controls = checked(lines, lines.build, STEPS, PARENT)
    new, arms = checked(sys.modules[__name__], build, STEPS, checksum(OUT/"plan.json"))
    cache = dense.sealed(training("land"))[1]
    state = torch.load(OUT/"epoch.pt", map_location="cpu", weights_only=True)
    counts = state["models"][ARMS[0]]["counts"]
    regions = int(state["models"][ARMS[0]]["regions"])
    require(state["cache"] == cache and N <= regions <= N*GRID**2 and
            ((counts > 0) & (counts < regions)).all() and
            all(state[k][a] is state[k][ARMS[0]] for k in ("models", "opts") for a in ARMS),
            "Different training state")
    paired = defaultdict(list)
    for r in rows:
        paired[key(r)].append(r)
    totals = {a:np.zeros((11, 4), np.int64) for a in (BASE, *ARMS)}

    def maps(tile):
        guard()
        pred = dict(new(tile), line_pair=old(tile)[BASE])
        y = target(root, paired[tile][0])
        for row in paired[tile]:
            k = row["foreground"]
            for a, p in pred.items():
                totals[a][k] += prior.omissions(p, y, k)
        return pred

    pairs = list(combinations(["tiles", BASE, *ARMS], 2))
    report = compare_maps(OUT, root, rows, {BASE:controls[BASE], **arms}, maps, pairs)
    require(report["rows"][BASE] == parse(lines.OUT/"audit.json")["rows"][BASE]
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
    report.update(reference=REFERENCE, presence=TILE, cache=cache, regions=regions,
                  counts=counts.tolist(), omissions=omissions_by_arm,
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
