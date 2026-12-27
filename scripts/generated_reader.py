"""Can a learned reader recover land classes directly from a frozen generated map code?"""
from collections import Counter
from contextlib import redirect_stdout
import fcntl
from io import StringIO
from itertools import combinations
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.generated_reader import ARMS, MapReader, training_input, valid_cells
from scripts import palette_guidance as guide, land_context, land_trial, land_detail
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, target, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"generated-reader"
PARENT = "2436990acb2246d0c75f8644361494319f69f08fe3fd3ef1897d1adb5ccb964b"
REFERENCE = "c399c221d10d9ef0948d5ec5dd272ebc74c0f20f9ed13ac943843c61efd427a4"
MODEL = "e181e7da44cb12ef4717e56eb83228c6ec53205d1a536310cee640f319f2e7a1"
BASE = "center_sharp"
BATCH, EPOCHS, STEPS, SEED = guide.BATCH, guide.EPOCHS, guide.STEPS, guide.SEED
LR = .001
origin = guide.origin


def guard():
    guide.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(name):
    require(name in ARMS, "Unknown readout")
    return MapReader(name == "read_neighbors").to(memory_format=torch.channels_last)


def plan():
    cfg = guide.plan()
    files = ("plan.json", "inference.json", "predictions.json", "scores.json", "rgb-index.json",
             "audit.json", "private-gallery.json")
    require(checksum(guide.OUT/"plan.json") == PARENT and parse(guide.OUT/"plan.json") == cfg and
            checksum(guide.OUT/"audit.json") == REFERENCE and checksum(guide.OUT/"epoch.pt") == MODEL and
            parse(guide.OUT/"inference.json") == dict(plan=PARENT, weights=MODEL) and
            (guide.OUT/"verified.sha256").read_text().splitlines() ==
            [checksum(guide.OUT/f)+"  "+f for f in files], "Wrong frozen map generator")
    paths = ("scripts/generated_reader.py", "scripts/run_generated_reader.sh", "qwen_rs/generated_reader.py",
             "scripts/land_context.py", "scripts/land_detail_audit.py", "scripts/land_trial.py",
             "scripts/land_detail.py", "scripts/map_aligned.py", "scripts/cpu_adam.py")
    return dict(train=DIGEST, val=SAT_SHA, arms=list(ARMS), parent=PARENT, reference=REFERENCE, source=MODEL,
                branch=BASE, seed=SEED, lr=LR, batch=BATCH, epochs=EPOCHS, steps=STEPS,
                primary="read_generated - center_sharp", resolution=256, loss="weighted CE and dice",
                params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**cfg["code"], **{f:checksum(Path(f)) for f in paths}})


def frozen():
    net = origin.frozen(parse(origin.OUT/"plan.json"))
    sam = guide.center.load_model()
    state = torch.load(guide.OUT/"epoch.pt", weights_only=True, map_location="cpu")
    require(state["epoch"] == EPOCHS and state["steps"] == STEPS and
            state["plan"] == parse(guide.OUT/"plan.json"), "Incomplete generator")
    head = guide.build(BASE)
    head.load_state_dict(state["models"][BASE], strict=True)
    return net, sam, head.eval().requires_grad_(False)


@torch.no_grad()
def generate(models, x, z, q, s):
    net, sam, head = models
    q, s = (t.float().contiguous(memory_format=torch.channels_last) for t in (q, s))
    base, patch = guide.condition(BASE, *guide.signals(net, sam, x, z.float(), q, s))
    return base + head(patch)


def initialize():
    torch.manual_seed(SEED)
    heads = {k:build(k) for k in ARMS}
    for net in heads.values():
        net.load_state_dict(heads[ARMS[0]].state_dict())
    return heads, {k:torch.optim.AdamW(h.parameters(), lr=LR, weight_decay=.01) for k,h in heads.items()}


def status(stage, n, total, **extra):
    guard()
    write(OUT/"status.json", dict(stage=stage, n=n, total=total, train=DIGEST, val=SAT_SHA,
                                  plan=checksum(OUT/"plan.json"), **extra))
    print(stage, n, total, flush=True)


@torch.inference_mode()
def predict(heads, generated):
    out = {}
    for k,h in heads.items():
        y = h.eval()(generated)
        require(y.shape == (1, 11, 256, 256) and torch.isfinite(y).all(), "Invalid map logits")
        out[k] = F.interpolate(y, (512, 512), mode="bilinear", align_corners=False)[0].argmax(0).byte().numpy()
    return out


def binding(rows):
    features, seal = guide.center.dense.sealed(rows)
    link = dict(labels=origin.binding(), sam=seal)
    require(link == parse(guide.OUT/"audit.json")["cache"], "Changed training inputs")
    return features, link


def pilot_check(state, models, heads, generated):
    require(all(not p.requires_grad and p.grad is None for m in models for p in m.parameters()),
            "Generator changed")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"smoke.pt"
        torch.save(state, path)
        fresh, opts = initialize()
        require(land_context.load_state(path, fresh, opts, state["plan"], state["cache"]) == (1, 2),
                "Restore failure")
        a, b = [predict(h, generated[:1]) for h in (heads, fresh)]
        require(all(np.array_equal(a[k], b[k]) for k in ARMS), "Changed inference")
        for k in heads:
            torch.testing.assert_close(heads[k].state_dict(), fresh[k].state_dict(), atol=0, rtol=0)
        print("Verified frozen features, three readouts and checkpoint reload", flush=True)


def train(rows, cfg, models, pilot=False):
    require(len(rows) == 9100 and all(r["split"] == "train" for r in rows), "Only training tiles")
    features, link = binding(rows)
    labels = parse(origin.cache.OUT/"index.json")
    index = origin.fusion.index(rows)
    heads, opts = initialize()
    path, marker = OUT/"epoch.pt", OUT/"inference.json"
    first = 0
    if marker.exists():
        require(not pilot and parse(marker) == dict(weights=checksum(path), plan=checksum(OUT/"plan.json")),
                "Changed inference model")
    if path.exists():
        first, n = land_context.load_state(path, heads, opts, cfg, link)
        require(not pilot and 1 <= first <= EPOCHS and n == first*(STEPS//EPOCHS)
                and (not marker.exists() or first == EPOCHS), "Invalid checkpoint")
    with serial_adam():
        for ep in range(first, EPOCHS):
            order = np.random.default_rng(SEED+ep).permutation(len(rows))
            ds = guide.Inputs(rows, index, order[:2*BATCH] if pilot else order, labels, features)
            loader = DataLoader(ds, batch_size=BATCH, num_workers=0 if pilot else 3)
            require(len(loader) == (2 if pilot else STEPS//EPOCHS), "Wrong training budget")
            for i,(x,z,q,y,goal,s) in enumerate(loader):
                guard()
                step = ep*len(loader)+i+1
                generated = generate(models, x, z, q, s)
                hist = valid_cells(land_detail.histogram(y))
                scale = min(1., step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                losses = {}
                for k, h in heads.items():
                    features_in = training_input(k, generated, goal.float())
                    loss = land_detail.base.objective(h(features_in), hist)
                    losses[k] = guide.base.optimize(h, opts[k], loss, LR*scale)
                if pilot:
                    require(len(set(losses.values())) == len(ARMS), "Inoperative comparison")
                elif step == 1 or step % 50 == 0 or i+1 == len(loader):
                    status("train", step, STEPS, loss=losses)
            state = dict(plan=cfg, cache=link, epoch=ep+1, steps=step,
                         models={k:h.state_dict() for k,h in heads.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if pilot:
                pilot_check(state, models, heads, generated)
                return
            torch.save(state, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    if not marker.exists():
        write(marker, dict(plan=checksum(OUT/"plan.json"), weights=checksum(path)))
    return heads


class Forecast(guide.center.dense.Forecast):
    def __init__(self, models, heads, root):
        super().__init__(heads, root)
        self.generator = models

    @torch.inference_mode()
    def __call__(self, images):
        code = generate(self.generator, *self.features(images))
        result = predict(self.nets, code)
        # The sealed RGB map from the original generator is a post-prediction integrity check.
        tile = key(dict(images=images))
        raw = origin.cache.decode(self.models[1], code)
        with Image.open(guide.OUT/"rgb"/(tile+"-"+BASE+".png")) as im:
            require(np.array_equal(raw, np.asarray(im)), "Different frozen RGB generation")
        return result


def audit(root, rows, dest):
    torch.set_num_threads(2)
    source, scores = checked(guide, guide.build, STEPS, PARENT)
    original, prior = checked(guide.reg, guide.reg.build, STEPS, guide.center.PLAN)
    new, arms = checked(sys.modules[__name__], build, STEPS, checksum(OUT/"plan.json"))
    reference = parse(guide.OUT/"audit.json")
    link = binding(origin.cache.checked_rows())[1]
    require(torch.load(OUT/"epoch.pt", weights_only=True, map_location="cpu")["cache"] == link and
            checksum(guide.OUT/"rgb-index.json") == reference["colors"], "Different training or RGB index")
    hashes = parse(guide.OUT/"rgb-index.json")
    samples = {key(r):r for r in rows}
    edits = {k:Counter() for k in ARMS}

    def maps(tile):
        guard()
        out = new(tile)
        before = out[BASE] = source(tile)[BASE]
        out["to_center"] = original(tile)["to_center"]
        f = guide.OUT/"rgb"/(tile+"-"+BASE+".png")
        meta = guide.OUT/"rgb"/(tile+".json")
        require(checksum(meta) == hashes[tile] and checksum(f) == parse(meta)["hashes"][BASE], "RGB drift")
        with Image.open(f) as im:
            decoded, near = origin.cache.colors(np.asarray(im))
        require(np.array_equal(decoded, before), "Different color assignment")
        y = target(root, samples[tile])
        valid = y != 255
        for k, c in edits.items():
            changed = (out[k] != before) & valid
            good, bad = changed & (out[k] == y), changed & (before == y)
            c.update(changed=int(changed.sum()), corrected=int(good.sum()), damaged=int(bad.sum()),
                     near_correct=int((good & near).sum()), near_damage=int((bad & near).sum()))
        return out

    pairs = list(combinations(["to_center", BASE, *ARMS], 2))
    report = compare_maps(OUT, root, rows, {"to_center":prior["to_center"], BASE:scores[BASE], **arms}, maps, pairs)
    require(all(report["rows"][k] == reference["rows"][k] for k in ("to_center", BASE))
            and len(report["effects"]) == len(pairs) == 10, "Different baseline")
    for k,c in edits.items():
        m = np.array(report["rows"][k]["matrix"])
        require(m.sum()-np.trace(m) == reference["edits"][BASE]["wrong"]+c["damaged"]-c["corrected"],
                "Unmatched changes to classes")
    gallery(rows, new, ARMS, report, dest/"private-gallery.json")
    report.update(plan=checksum(OUT/"plan.json"), reference=REFERENCE, cache=link,
                  edits=edits, gallery=checksum(dest/"private-gallery.json"))
    write(dest/"audit.json", report)


def main(task):
    torch.set_num_threads(origin.cache.THREADS)
    require(__debug__ and task in ("prepare","run","check") and not torch.cuda.is_available(),"CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rows = origin.cache.checked_rows()
        cfg,path = plan(),OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg, "Changed plan")
        print("Plan",checksum(path),cfg["params"],flush=True)
        fixture = dict(plan=checksum(path), n=2*BATCH)
        if task=="prepare" and not (OUT/"smoke.json").exists():
            train(rows,cfg,frozen(),pilot=True)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture, "Missing training-only smoke")
        if task=="prepare":
            return
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Tile overlap")
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                models = frozen()
                nets = train(rows,cfg,models)
                land_trial.evaluate(nets,root,val,OUT,Forecast(models,nets,root),guard,status)
            audit(root,val,OUT)
        if task=="check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name), "Replay differs")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
