"""Controlled fine-tuning of the map head only. No changes to Qwen, semantic logits or VAE."""
from collections import Counter
from contextlib import redirect_stdout
import copy
import fcntl
from io import StringIO
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs import code_loss
from qwen_rs.latent_map import map_loss
from scripts import land_latent as origin, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import DIGEST, ROOT, SAT_SHA, key, target, validation, save_png, write
from scripts.night import checksum, parse, require


OUT = ROOT / "land-code-loss"
SOURCE = "3acf887c6ba2749f0d01432b7d54f97f34404c50b61b9e84ffa260f0b22a62c9"
SOURCE_PLAN = "0582a6f2a7badc8dd74f6c5cbd5810a64cf0d0fac3aedb5a5d0e84e19a09f01d"
PREDS = "e2167fa44504114d029eeff962cda59879da79d3641a53112a5963c0da97c099"
ARMS = code_loss.ARMS
BATCH, EPOCHS, STEPS = origin.BATCH, origin.EPOCHS, origin.STEPS
SEED = origin.SEED + origin.EPOCHS
HEAD_LR, READER_LR = .0003, .001
PAIRS = tuple((base, k) for k in ARMS for base in ("semantic", "generated")) + (
    ("code_plain", "code_boundary"), ("code_plain", "code_class"), ("code_plain", "code_joint"),
    ("code_boundary", "code_joint"), ("code_class", "code_joint"))


def guard():
    origin.guard()
    require(__debug__ and not (OUT / "stop").exists(), "Paused or disabled assertions")


def build(name):
    require(name in ARMS, "Unknown head")
    return origin.build().offset


def plan():
    cfg = origin.plan()
    require(parse(origin.OUT / "plan.json") == cfg and checksum(origin.OUT / "plan.json") == SOURCE_PLAN
            and checksum(origin.OUT / "audit.json") == SOURCE, "Changed initial model")
    source = parse(origin.OUT / "audit.json")
    require(checksum(origin.OUT / "epoch.pt") == source["weights"] and source["cache"] == origin.binding(),
            "Changed training features")
    code = {p: checksum(Path(p)) for p in ("qwen_rs/code_loss.py", "scripts/land_code_loss.py",
                                          "scripts/run_land_code_loss.sh")}
    return dict(train=DIGEST, val=SAT_SHA, parent=SOURCE_PLAN, reference=SOURCE, init=source["weights"],
                arms=list(ARMS), pairs=list(map(list, PAIRS)), epochs=EPOCHS, batch=BATCH, steps=STEPS, seed=SEED,
                params=sum(p.numel() for p in build(ARMS[0]).parameters()), class_weight=code_loss.CLASS_WEIGHT,
                boundary_weight=code_loss.BOUNDARY_WEIGHT, lr=HEAD_LR, reader_lr=READER_LR,
                reader_params=sum(p.numel() for p in code_loss.reader().parameters()),
                code={**cfg["code"], **code}, torch=str(torch.__version__), threads=origin.cache.THREADS)


def status(stage, n, total, **extra):
    guard()
    write(OUT / "status.json", dict(plan=checksum(OUT / "plan.json"), stage=stage, n=n, total=total,
                                    train=DIGEST, val=SAT_SHA, **extra))
    print(stage, n, total, flush=True)


@torch.no_grad()
def features(net, x, z, q):
    local = F.pixel_unshuffle(F.avg_pool2d(x, 2), 4)
    vision = F.interpolate(net.backbone.project(q), (64, 64), mode="bilinear", align_corners=False)
    logits = net.backbone.core(torch.cat((local, z / 3, vision), 1).contiguous(memory_format=torch.channels_last))
    probs = logits.softmax(1)
    base = F.conv2d(F.avg_pool2d(probs, 4), net.anchors.T[:, :, None, None])
    patch = torch.cat((F.pixel_unshuffle(probs, 4), z / 3, vision), 1)
    return base, patch.contiguous(memory_format=torch.channels_last)


def optimize(model, opt, loss, lr):
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    require(torch.isfinite(loss), "Non-finite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(loss.detach())


def update(net, heads, opts, aux, teacher, batch, step, pilot):
    x, z, q, y, goal = batch
    z, q, goal = z.float(), q.float().contiguous(memory_format=torch.channels_last), goal.float()
    base, patch = features(net, x, z, q)
    hist, valid, mixed = masks = code_loss.supervision(origin.parent.detail.histogram(y))
    if pilot and step == 1:
        with torch.no_grad():
            _, p, d = net(x, z, q)
            require(torch.equal(base, p) and torch.equal(net.offset(patch), d), "Different start")
            ref = code_loss.objective("code_plain", aux, p+d, goal, masks)
            torch.testing.assert_close(ref, map_loss(p+d, goal, y), rtol=0, atol=0)
            require(valid.sum() > 0 and (valid * mixed).sum() > 0, "Missing pilot boundaries")
    factor = min(1., step/100) * (.05 + .95 * (1 + math.cos(math.pi * step/STEPS)) / 2)
    # Fit only to the archived training labels. Never fit the reader to generated codes.
    aux.train().requires_grad_(True)
    error = code_loss.class_error(aux, goal, hist)
    losses = dict(reader=optimize(aux, teacher, code_loss.normalized(error, valid), READER_LR*factor))
    aux.eval().requires_grad_(False)
    for name, head in heads.items():
        pred = base + head(patch)
        loss = code_loss.objective(name, aux, pred, goal, masks)
        losses[name] = optimize(head, opts[name], loss, HEAD_LR*factor)
    return losses


def train(net, rows, cfg, pilot=False):
    require(len(rows) == 9100 and all(r["split"] == "train" for r in rows), "Expected training tiles only")
    torch.manual_seed(SEED)
    heads = {k: copy.deepcopy(net.offset).train().requires_grad_(True) for k in ARMS}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=HEAD_LR, weight_decay=.01) for k, m in heads.items()}
    aux = code_loss.reader().to(memory_format=torch.channels_last)
    teacher = torch.optim.AdamW(aux.parameters(), lr=READER_LR, weight_decay=.01)
    index = origin.fusion.index(rows)
    labels = parse(origin.cache.OUT / "index.json")
    stamp = origin.binding()
    path = OUT / "epoch.pt"
    first = 0
    if not pilot and path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        first = saved["epoch"]
        require(saved["plan"] == cfg and saved["cache"] == stamp and 1 <= first <= EPOCHS, "Wrong checkpoint")
        for k in ARMS:
            heads[k].load_state_dict(saved["models"][k], strict=True)
            opts[k].load_state_dict(saved["opts"][k])
        aux.load_state_dict(saved["reader"], strict=True)
        teacher.load_state_dict(saved["teacher"])
    with serial_adam():
        for ep in range(first, EPOCHS):
            ids = np.random.default_rng(SEED + ep).permutation(len(rows))
            ds = origin.Inputs(rows, index, ids[:2*BATCH] if pilot else ids, labels)
            batches = DataLoader(ds, batch_size=BATCH, num_workers=0 if pilot else 3)
            require(len(batches) == (2 if pilot else STEPS // EPOCHS), "Wrong epoch size")
            for i, batch in enumerate(batches):
                guard()
                step = ep*len(batches) + i + 1
                losses = update(net, heads, opts, aux, teacher, batch, step, pilot)
                if pilot:
                    print("Training-only pilot", step, losses, flush=True)
                elif step == 1 or i+1 == len(batches) or step % 50 == 0:
                    status("train", step, STEPS, loss=losses)
            if pilot:
                require(not any(p.grad is not None or p.requires_grad for p in net.parameters())
                        and not any(p.grad is not None for p in aux.parameters()), "Leaked gradients")
                for a, b in PAIRS[-5:]:
                    require(not torch.equal(heads[a][-1].weight, heads[b][-1].weight), "Ineffective treatment")
                x, z, q, _, _ = batch
                codec = origin.vae.encoder()
                maps, raw = render(net, heads, codec, x[:1], z[:1].float(), q[:1].float())
                require(set(maps) == set(ARMS) and all(np.array_equal(maps[k], origin.cache.colors(raw[k])[0])
                        for k in ARMS), "Bad map readback")
                return
            tmp = OUT / "epoch.tmp"
            torch.save(dict(plan=cfg, cache=stamp, epoch=ep+1, models={k:m.state_dict() for k,m in heads.items()},
                            opts={k:o.state_dict() for k,o in opts.items()}, reader=aux.state_dict(),
                            teacher=teacher.state_dict()), tmp)
            tmp.replace(path)
    write(OUT / "inference.json", dict(plan=checksum(OUT / "plan.json"), weights=checksum(path)))


def frozen(cfg):
    path = OUT / "epoch.pt"
    require(parse(OUT / "inference.json") == dict(weights=checksum(path), plan=checksum(OUT / "plan.json")),
            "Different model")
    s = torch.load(path, map_location="cpu", weights_only=True)
    require(s["plan"] == cfg and s["epoch"] == EPOCHS and s["cache"] == origin.binding(), "Wrong model")
    heads = {}
    for k in (*ARMS, "reader"):
        is_reader = k == "reader"
        model = code_loss.reader() if is_reader else build(k)
        model.load_state_dict(s["reader"] if is_reader else s["models"][k], strict=True)
        opt = s["teacher"] if is_reader else s["opts"][k]
        require(len(opt["state"]) == len(list(model.parameters())) and
                all(int(x["step"]) == STEPS for x in opt["state"].values()) and
                all(torch.isfinite(x).all() for x in model.state_dict().values()), "Invalid trained head")
        if not is_reader:
            heads[k] = model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    return heads


@torch.inference_mode()
def render(net, heads, codec, x, z, q):
    base, patch = features(net, x, z, q)
    raw = {k:origin.cache.decode(codec, base+model.eval()(patch)) for k,model in heads.items()}
    return {k:origin.cache.colors(a)[0] for k,a in raw.items()}, raw


class Forecast:
    def __init__(self, net, heads, root):
        self.net, self.heads, self.root = net, heads, root
        self.codec, self.vision = origin.vae.encoder(), origin.fusion.visual.encoder()
        (OUT / "rgb").mkdir(exist_ok=True)

    @torch.inference_mode()
    def __call__(self, images):
        row = dict(images=images)
        x = origin.vae.images(self.root, [row])
        z = origin.vae.encode(self.codec, x).half().float()
        q = torch.from_numpy(origin.fusion.visual.encode(self.vision, x))[None].float()
        maps, raw = render(self.net, self.heads, self.codec, x, z, q.contiguous(memory_format=torch.channels_last))
        tile = key(row)
        hashes = {}
        for k, a in raw.items():
            path = OUT / "rgb" / (tile+"-"+k+".png")
            save_png(path, a)
            hashes[k] = checksum(path)
        write(OUT / "rgb" / (tile+".json"), dict(config=checksum(OUT / "inference.json"), hashes=hashes))
        return maps


def audit(root, rows, dest):
    torch.set_num_threads(2)
    read, scores = checked(sys.modules[__name__], build, STEPS, checksum(OUT / "plan.json"))
    ref = parse(origin.OUT / "audit.json")
    require(checksum(origin.OUT / "predictions.json") == PREDS and
            checksum(origin.OUT / "scores.json") == ref["scores"], "Changed control")
    prior = parse(origin.OUT / "predictions.json")
    metrics = parse(origin.OUT / "scores.json")["rows"]
    controls = dict(semantic=metrics["semantic"], generated=metrics["generated"], **scores)
    ids = {key(r):r for r in rows}
    marker = checksum(OUT / "inference.json")
    edits = {k:Counter() for k in ARMS}
    records = {}

    def collect(tile):
        guard()
        maps = read(tile)
        for k in ("semantic", "generated"):
            f = origin.OUT / k / (tile+".png")
            require(checksum(f) == prior[k+tile], "Different reference map")
            with Image.open(f) as im:
                maps[k] = np.array(im)
        path = OUT / "rgb" / (tile+".json")
        records[tile] = checksum(path)
        meta = parse(path)
        require(meta["config"] == marker, "Changed generation")
        y = target(root, ids[tile])
        valid = y != 255
        hist = origin.parent.detail.histogram(torch.from_numpy(y)[None])
        band = origin.parent.detail.band(hist)
        near_edge = F.interpolate(band.float(), scale_factor=2, mode="nearest")[0, 0].bool().numpy() & valid
        base = maps["generated"]
        for k, count in edits.items():
            f = OUT / "rgb" / (tile+"-"+k+".png")
            require(checksum(f) == meta["hashes"][k], "Different generated RGB")
            with Image.open(f) as im:
                pred, near = origin.cache.colors(np.array(im))
            require(np.array_equal(pred, maps[k]), "Inconsistent nearest color")
            changed = valid & (base != pred)
            count.update(valid=int(valid.sum()), near=int((valid & near).sum()),
                         wrong=int((valid & (pred != y)).sum()), changed=int(changed.sum()),
                         corrected=int((changed & (pred == y)).sum()), damaged=int((changed & (base == y)).sum()),
                         band=int(near_edge.sum()), band_wrong=int((near_edge & (pred != y)).sum()),
                         band_before=int((near_edge & (base != y)).sum()))
        return maps

    report = compare_maps(OUT, root, rows, controls, collect, PAIRS)
    require(all(report["rows"][n] == ref["rows"][n] for n in ("semantic", "generated")) and
            len(report["effects"]) == len(PAIRS) and len(records) == 500, "Changed validation")
    matrix = np.array(report["rows"]["generated"]["matrix"])
    for entry in edits.values():
        require(entry["valid"] == matrix.sum() and entry["band"] > 0 and
                entry["wrong"] == matrix.sum()-np.trace(matrix)+entry["damaged"]-entry["corrected"],
                "Incorrect counts")
    gallery(rows, read, ARMS, report, dest / "private-gallery.json")
    write(dest / "rgb-index.json", records)
    report.update(reference=SOURCE, plan=checksum(OUT / "plan.json"), cache=origin.binding(), edits=edits,
                  colors=checksum(dest / "rgb-index.json"), gallery=checksum(dest / "private-gallery.json"))
    write(dest / "audit.json", report)


def main(task):
    torch.set_num_threads(origin.cache.THREADS)
    require(task in ("prepare", "train", "evaluate", "score", "check"), "Unknown action")
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rows = origin.cache.checked_rows()
        cfg = plan()
        path = OUT / "plan.json"
        if task == "prepare" and not path.exists():
            write(path, cfg)
        require(parse(path) == cfg, "Different plan")
        print("Plan", checksum(path), cfg["params"], cfg["reader_params"], flush=True)
        fixture = dict(plan=checksum(path), n=2*BATCH)
        net = origin.frozen(parse(origin.OUT / "plan.json"))
        if task == "prepare" and not (OUT / "smoke.json").exists():
            train(net, rows, cfg, pilot=True)
            write(OUT / "smoke.json", fixture)
        require(parse(OUT / "smoke.json") == fixture, "Missing pilot")
        if task == "prepare":
            return
        if task == "train" and not (OUT / "inference.json").exists():
            train(net, rows, cfg)
        heads = frozen(cfg)
        if task == "train":
            return
        root, val = validation("land", rows)
        if task == "evaluate":
            state = OUT / "status.json"
            if not state.exists() or parse(state)["stage"] != "complete":
                land_trial.evaluate(heads, root, val, OUT, Forecast(net, heads, root), guard, status)
        elif task == "score" and not (OUT / "audit.json").exists():
            audit(root, val, OUT)
        elif task == "check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root, val, Path(tmp))
                for name in ("audit.json", "private-gallery.json", "rgb-index.json"):
                    require(checksum(Path(tmp) / name) == checksum(OUT / name), "Replay mismatch")
            print("Replayed", checksum(OUT / "audit.json"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
