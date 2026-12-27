"""Aligned generated map codes, matched readers, and optional clean-code supervision."""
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
from torch.utils.data import DataLoader

from qwen_rs.registered_reader import ARMS, SOURCES, build, codes, reader_loss, supervision
from scripts import generated_reader as reader, map_registration as reg
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, target, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"registered-reader"
PARENT = "7b0858a0a4280ffbb439015b7fa84eedbd6a8b1099170553a7c07333c5f146da"
REFERENCE = "b312ff749f45892cfaad1d1c2d749355cd4fe3ae3997e0057772f02b8f6baacc"
MODEL = "0856900ccf8c33817e4d3bcd1152f87e2f33f0184c4fca2f811f7930a1fdf501"
SEAL = "26662b547ddc19557d45c546682f7350352b42d6f404e15158d20cbdb5efd330"
BATCH, EPOCHS, STEPS, SEED, LR = reader.BATCH, reader.EPOCHS, reader.STEPS, reader.SEED, reader.LR
guide, origin, land_trial = reader.guide, reader.origin, reader.land_trial


def guard():
    reg.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    cfg = reg.plan()
    require(checksum(reg.OUT/"plan.json") == PARENT and parse(reg.OUT/"plan.json") == cfg and
            checksum(reg.OUT/"audit.json") == REFERENCE and checksum(reg.OUT/"epoch.pt") == MODEL and
            parse(reg.OUT/"inference.json") == dict(plan=PARENT, weights=MODEL) and
            checksum(reg.OUT/"verified.sha256") == SEAL, "Changed generator")
    files = ("plan.json", "inference.json", "predictions.json", "scores.json", "rgb-index.json",
             "audit.json", "private-gallery.json", "targets/index.json")
    require((reg.OUT/"verified.sha256").read_text().splitlines() ==
            [checksum(reg.OUT/f)+"  "+f for f in files], "Unsealed generator")
    paths = ("qwen_rs/registered_reader.py", "scripts/registered_reader.py", "scripts/run_registered_reader.sh")
    return dict(train=DIGEST, val=SAT_SHA, arms=list(ARMS), parent=PARENT, reference=REFERENCE, source=MODEL,
                sources=SOURCES, seed=SEED, lr=LR, batch=BATCH, epochs=EPOCHS, steps=STEPS, median=cfg["median"],
                primary="decode_center - map_center", resolution=256, paired_clean_weight=.5,
                params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**reader.plan()["code"], **cfg["code"], **{f:checksum(Path(f)) for f in paths}})


def binding(rows):
    link = reg.binding(rows)
    require(link == parse(reg.OUT/"audit.json")["cache"], "Changed registration or feature cache")
    return link


def frozen(rows):
    net = origin.frozen(parse(origin.OUT/"plan.json"))
    sam = guide.center.load_model()
    heads,opts = reg.initialize(net)
    require(reg.restore(reg.OUT/"epoch.pt", reg.plan(), binding(rows), heads, opts) == (EPOCHS, STEPS),
            "Incomplete generator")
    return tuple(m.eval().requires_grad_(False) for m in (net,sam,*heads.values()))


@torch.no_grad()
def generate(models, x, z, q, s):
    net,sam,*heads = models
    args = reg.features(net, sam, x, z, q, s)
    return codes(*args, dict(zip(reg.ARMS, heads, strict=True)))


def predict(heads, generated):
    return {k:reader.predict({k:h}, generated[SOURCES[k]])[k] for k,h in heads.items()}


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


def pilot_check(state, models, heads, generated):
    require(all(not p.requires_grad and p.grad is None for m in models for p in m.parameters()),
            "Generator changed")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"smoke.pt"
        torch.save(state, path)
        fresh, opts = initialize()
        require(reader.land_context.load_state(path, fresh, opts, state["plan"], state["cache"]) == (1, 2),
                "Restore failure")
        a, b = [predict(h, {k:z[:1] for k,z in generated.items()}) for h in (heads, fresh)]
        require(all(np.array_equal(a[k], b[k]) for k in ARMS), "Changed inference")
        for k in heads:
            torch.testing.assert_close(heads[k].state_dict(), fresh[k].state_dict(), atol=0, rtol=0)
        print("Verified frozen features, four readouts and checkpoint reload", flush=True)


def train(rows, cfg, models, pilot=False):
    require(len(rows) == 9100 and all(r["split"] == "train" for r in rows), "Only training tiles")
    link, shifts = binding(rows), reg.selected(rows)
    index = parse(reg.CACHE/"index.json")
    require(set(index) == set(shifts), "Incomplete paired supervision")
    heads, opts = initialize()
    path, marker = OUT/"epoch.pt", OUT/"inference.json"
    first = 0
    if marker.exists():
        require(not pilot and parse(marker) == dict(weights=checksum(path), plan=checksum(OUT/"plan.json")),
                "Changed inference model")
    if path.exists():
        first, n = reader.land_context.load_state(path, heads, opts, cfg, link)
        require(not pilot and 1 <= first <= EPOCHS and n == first*(STEPS//EPOCHS)
                and (not marker.exists() or first == EPOCHS), "Invalid checkpoint")
    with serial_adam():
        for ep in range(first, EPOCHS):
            order = np.random.default_rng(SEED+ep).permutation(len(rows))
            if pilot:
                moved = [i for i,r in enumerate(rows) if key(r) in shifts]
                fixed = [i for i,r in enumerate(rows) if key(r) not in shifts]
                order = [j for pair in zip(moved[:BATCH], fixed[:BATCH], strict=True) for j in pair]
            ds = reg.Inputs(rows, order, shifts, cfg, index)
            loader = DataLoader(ds, batch_size=BATCH, num_workers=0 if pilot else 3)
            require(len(loader) == (2 if pilot else STEPS//EPOCHS), "Wrong training budget")
            for i,(x,z,q,y,goal,s) in enumerate(loader):
                guard()
                step = ep*len(loader)+i+1
                generated = generate(models, x, z, q, s)
                hist = supervision(y, reader.land_detail.histogram)
                scale = min(1., step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                losses = {}
                for k, h in heads.items():
                    loss = reader_loss(k, h, generated, goal, hist, reader.land_detail.base.objective)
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
        generated = generate(self.generator, *self.features(images))
        result = predict(self.nets, generated)
        # The original color maps never enter the prediction.
        tile = key(dict(images=images))
        for name, z in generated.items():
            raw = reg.codec.decode(self.models[1], z)
            with Image.open(reg.OUT/"rgb"/(tile+"-"+name+".png")) as im:
                require(np.array_equal(raw, np.asarray(im)), "Different generated RGB")
        return result


def audit(root, rows, dest):
    torch.set_num_threads(2)
    old, scores = checked(reg, reg.build, STEPS, PARENT)
    new, arms = checked(sys.modules[__name__], build, STEPS, checksum(OUT/"plan.json"))
    ref = parse(reg.OUT/"audit.json")
    link = binding(origin.cache.checked_rows())
    require(torch.load(OUT/"epoch.pt", weights_only=True, map_location="cpu")["cache"] == link and
            checksum(reg.OUT/"rgb-index.json") == ref["colors"], "Changed inference source")
    hashes = parse(reg.OUT/"rgb-index.json")
    samples = {key(r):r for r in rows}
    edits = {k:Counter() for k in ARMS}

    def maps(tile):
        guard()
        out = {**old(tile), **new(tile)}
        meta = reg.OUT/"rgb"/(tile+".json")
        require(checksum(meta) == hashes[tile], "RGB index drift")
        y = target(root, samples[tile])
        valid = y != 255
        band = (reg.zones.areas(y) == 1) & valid
        near = {}
        for name in reg.ARMS:
            f = reg.OUT/"rgb"/(tile+"-"+name+".png")
            require(checksum(f) == parse(meta)["hashes"][name], "Changed frozen RGB")
            with Image.open(f) as im:
                decoded, near[name] = reg.codec.colors(np.asarray(im))
            require(np.array_equal(decoded, out[name]), "Palette drift")
        for k, c in edits.items():
            name = SOURCES[k]
            before = out[name]
            changed = (out[k] != before) & valid
            good, bad = changed & (out[k] == y), changed & (before == y)
            c.update(changed=int(changed.sum()), corrected=int(good.sum()), damaged=int(bad.sum()),
                     near_correct=int((good & near[name]).sum()), near_damage=int((bad & near[name]).sum()),
                     edge_correct=int((good & band).sum()), edge_damage=int((bad & band).sum()),
                     edge_wrong=int(((out[k] != y) & band).sum()))
        return out

    pairs = list(combinations([*reg.ARMS, *ARMS], 2))
    report = compare_maps(OUT, root, rows, {**scores, **arms}, maps, pairs)
    require(all(report["rows"][k] == ref["rows"][k] for k in reg.ARMS)
            and len(report["effects"]) == len(pairs) == 21, "Changed controls")
    for k,c in edits.items():
        m = np.array(report["rows"][k]["matrix"])
        e = ref["edits"][SOURCES[k]]
        require(m.sum() == e["valid"] and m.sum()-np.trace(m) == e["wrong"]+c["damaged"]-c["corrected"]
                and c["edge_wrong"] == e["band_wrong"]+c["edge_damage"]-c["edge_correct"],
                "Unmatched changes to classes")
    gallery(rows, new, ARMS, report, dest/"private-gallery.json")
    report.update(plan=checksum(OUT/"plan.json"), reference=REFERENCE, cache=link, sources=SOURCES,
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
            train(rows,cfg,frozen(rows),pilot=True)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture, "Missing training-only smoke")
        if task=="prepare":
            return
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Tile overlap")
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                models = frozen(rows)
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
