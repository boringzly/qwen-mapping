"""Test whether the generated map code improves a frozen multiscale classifier."""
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

from qwen_rs.path_reader import ARMS, build, logits
from qwen_rs.registered_reader import supervision
from torch.nn import functional as F
from scripts import generated_reader as reader, map_registration as reg, path_palette as gen
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, target, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"path-reader"
PARENT = "6e8b0176f6a6bcc24004526b6cc2aeba7e2d556b0dc1abb02e178014fa46805a"
REFERENCE = "eed48a3b1502fbc26a59595e665ba7671cdc7e6c9c2fd861ff774ce62bb3798a"
MODEL = "0621e1ca4787af814de2720e7fbab6537bd6e88157e4f24832b6d14827e59e85"
SEAL = "d18d6613a80a1a94350db440e44f02b0d4931d4b8d1e82696a8842133c470be4"
BATCH, EPOCHS, STEPS, SEED, LR = reader.BATCH, reader.EPOCHS, reader.STEPS, reader.SEED, reader.LR
guide, origin, land_trial = reader.guide, reader.origin, reader.land_trial
HARD, BASE = "path_hard", "path_square"


def guard():
    gen.guard()
    require(not (OUT/"stop").exists(),"Paused")


def plan():
    cfg = gen.plan()
    require(checksum(gen.OUT/"plan.json")==PARENT and parse(gen.OUT/"plan.json")==cfg and
            checksum(gen.OUT/"audit.json")==REFERENCE and checksum(gen.OUT/"epoch.pt")==MODEL and
            parse(gen.OUT/"inference.json")==dict(plan=PARENT, weights=MODEL) and
            checksum(gen.OUT/"verified.sha256")==SEAL, "Changed full model")
    for line in (gen.OUT/"verified.sha256").read_text().splitlines():
        sha,name = line.split("  ")
        require(checksum(gen.OUT/name)==sha, "Unsealed generator")
    files = ("qwen_rs/path_reader.py","qwen_rs/generated_reader.py","qwen_rs/registered_reader.py",
             "scripts/path_reader.py","scripts/run_path_reader.sh")
    return dict(train=DIGEST,val=SAT_SHA,arms=list(ARMS),parent=PARENT,reference=REFERENCE,source=MODEL,
                guide=gen.source.AUDIT,seed=SEED,lr=LR,batch=BATCH,epochs=EPOCHS,steps=STEPS,median=cfg["median"],
                primary="map_skip - prior_skip",resolution=256,params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**cfg["code"], **{f:checksum(Path(f)) for f in files}})


def binding(rows):
    link = reg.binding(rows)
    require(link==parse(gen.OUT/"audit.json")["cache"], "Changed alignment or training cache")
    return link


def frozen(rows):
    net = gen.origin.frozen(parse(gen.origin.OUT/"plan.json"))
    land = gen.source.load_model()
    heads,opts = gen.initialize(net)
    require(gen.land_context.load_state(gen.OUT/"epoch.pt",heads,opts,gen.plan(),binding(rows))==(EPOCHS,STEPS),
            "Unfinished generator")
    return tuple(m.eval().requires_grad_(False) for m in (net,land,heads[HARD]))


@torch.no_grad()
def generate(models,x,z,q,s):
    net,land,head = models
    cls,args = gen.features(net,land,x,z,q,s)
    initial,patch = args[HARD]
    return dict(cls=cls,initial=initial,generated=initial+head(patch))


def decode(y):
    require(y.shape==(1,11,256,256) and torch.isfinite(y).all(),"Invalid class scores")
    return F.interpolate(y,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()


@torch.inference_mode()
def predict(heads,generated):
    return {k:decode(logits(k,h.eval(),generated)) for k,h in heads.items()}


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
        print("Verified frozen features, three readouts and checkpoint reload", flush=True)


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
            for i,(x,z,q,y,_,s) in enumerate(loader):
                guard()
                step = ep*len(loader)+i+1
                generated = generate(models, x, z, q, s)
                hist = supervision(y, reader.land_detail.histogram)[1]
                scale = min(1., step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
                losses = {}
                for k, h in heads.items():
                    out = logits(k,h,generated)
                    if pilot and i==0:
                        expected = torch.zeros_like(out) if k=="map_only" else generated["cls"]
                        require(torch.equal(out,expected),"Wrong initial output")
                    loss = reader.land_detail.base.objective(out,hist)
                    losses[k] = guide.base.optimize(h, opts[k], loss, LR*scale)
                if pilot:
                    require((i==0 and losses["map_skip"]==losses["prior_skip"]) or
                            (i==1 and len(set(losses.values()))==len(ARMS)),"Inoperative comparison")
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
        tile = key(dict(images=images))
        raw = gen.codec.decode(self.models[1],generated["generated"])
        with Image.open(gen.OUT/"rgb"/(tile+"-"+HARD+".png")) as im:
            require(np.array_equal(raw,np.asarray(im)),"Different generated RGB")
        with Image.open(gen.source.OUT/BASE/(tile+".png")) as im:
            require(np.array_equal(decode(generated["cls"]),np.asarray(im)), "Different frozen classifier")
        return result


def audit(root,rows,dest):
    torch.set_num_threads(2)
    generated,all_maps = checked(gen,gen.build,STEPS,PARENT)
    direct,cls = checked(gen.source.study,gen.source.study.build,gen.source.study.STEPS,gen.source.PLAN)
    current,arms = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    ref = parse(gen.OUT/"audit.json")
    link = binding(gen.codec.checked_rows())
    require(torch.load(OUT/"epoch.pt",weights_only=True,map_location="cpu")["cache"]==link and
            checksum(gen.OUT/"rgb-index.json")==ref["colors"],"Input binding drift")
    hashes = parse(gen.OUT/"rgb-index.json")
    samples = {key(r):r for r in rows}
    edits = {k:Counter() for k in ARMS}

    def maps(tile):
        guard()
        out = {HARD:generated(tile)[HARD],BASE:direct(tile)[BASE],**current(tile)}
        meta = gen.OUT/"rgb"/(tile+".json")
        require(checksum(meta)==hashes[tile],"RGB drift")
        f = gen.OUT/"rgb"/(tile+"-"+HARD+".png")
        require(checksum(f)==parse(meta)["hashes"][HARD],"Changed generated RGB")
        with Image.open(f) as im:
            decoded,near = gen.codec.colors(np.asarray(im))
        require(np.array_equal(decoded,out[HARD]),"Palette drift")
        y = target(root,samples[tile])
        valid = y!=255
        band = (reg.zones.areas(y)==1)&valid
        for k,c in edits.items():
            good = valid&(out[k]==y)
            wrong = valid&~good
            c.update(valid=int(valid.sum()),wrong=int(wrong.sum()),near_wrong=int((wrong&near).sum()),
                     band_wrong=int((band&wrong).sum()),band=int(band.sum()))
            for before,name in ((HARD,"map"),(BASE,"classifier")):
                c[name+"_corrected"] += int((good&(out[before]!=y)).sum())
                c[name+"_damaged"] += int((wrong&(out[before]==y)).sum())
        return out

    pairs = list(combinations([BASE,HARD,*ARMS],2))
    report = compare_maps(OUT,root,rows,{BASE:cls[BASE],HARD:all_maps[HARD],**arms},maps,pairs)
    require(all(report["rows"][k]==ref["rows"][k] for k in (BASE,HARD)) and
            len(report["effects"])==len(pairs)==10, "Changed controls")
    for k,e in edits.items():
        for before,name in ((HARD,"map"),(BASE,"classifier")):
            m = np.array(report["rows"][before]["matrix"])
            require(e["wrong"]==int(m.sum()-np.trace(m))+e[name+"_damaged"]-e[name+"_corrected"] and
                    e["valid"]==m.sum() and e["band"]==ref["edits"][HARD]["band"],"Changed counts")
    gallery(rows,current,ARMS,report,dest/"private-gallery.json")
    report.update(plan=checksum(OUT/"plan.json"),reference=REFERENCE,cache=link,
                  edits=edits,gallery=checksum(dest/"private-gallery.json"))
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(origin.cache.THREADS)
    require(__debug__ and task in ("prepare","run","check") and not torch.cuda.is_available(),"CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rows = gen.codec.checked_rows()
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
