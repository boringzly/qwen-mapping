"""Continue identical joint weights on exactly two matched passes through the training data."""
import copy
import fcntl
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from qwen_rs.temporal_balance import ARMS, balanced_objective
from scripts import temporal_train as parent, temporal_audit as audit
from scripts.cpu_adam import serial_adam
from scripts.map_data import ROOT, CD_SHA, DIGEST, training, write
from scripts.night import checksum, parse, require

OUT = ROOT / "cd-balance"
SEED, EPOCHS, BATCH = 1227, 2, 8
STEPS = EPOCHS * (13200 // BATCH)
PARTS = 8
ANCHOR = "bb6d2ba52fb4f12538c3416e32f3e1b0a5669d2da92769b6eedd56c5fa5152ed"
SOURCE = "2be46377c3a3f197b09cbccf843342ebcf26caadeba366e85232b6eacf80d077"
SYSTEM = "1f62699e91646da3f402f8b2d9ecd73bb29a17083312250b82e79299cbf68eca"


def guard():
    audit.guard()
    require(not (OUT/"stop").exists() and not (ROOT.parent/"transfer-v1"/"stop").exists(), "Paused")


def plan():
    guard()
    require(parse(parent.OUT/"plan.json") == parent.protocol() and
            checksum(parent.OUT/"epoch.pt") == ANCHOR and
            checksum(parent.OUT/"inference.json") == audit.SOURCE["inference"] and
            checksum(audit.OUT/"scores.json") == SOURCE and
            checksum(ROOT/"auto-fusion"/"audit.json") == SYSTEM and
            parse(ROOT/"auto-fusion"/"checked.json")["sha"] == SYSTEM, "Different parent")
    files = ("scripts/temporal_balance.py", "scripts/temporal_balance_eval.py",
             "scripts/run_temporal_balance.sh", "qwen_rs/temporal_balance.py",
             "scripts/temporal_train.py", "scripts/temporal_audit.py", "scripts/transfer_audit.py",
             "qwen_rs/temporal_selection.py", "qwen_rs/change_agreement.py", "scripts/cpu_adam.py")
    return dict(train=DIGEST, val=CD_SHA, train_n=13200, val_n=22248, seed=SEED, batch=BATCH,
                arms=list(ARMS), control="control", primary="sparse", anchor=ANCHOR, source=SOURCE,
                system=SYSTEM, routing="both_open", job="q_land", steps=STEPS, epochs=EPOCHS,
                lr=.00005, weight_decay=.01, threshold=.5, small=.01, local=128, parts=PARTS,
                threads=8, adam_threads=1, code={f:checksum(Path(f)) for f in files})


def initialize(rows):
    original, binding = parent.frozen(rows)
    require(binding == audit.SOURCE["inference"], "Unexpected source weights")
    ref = original["joint"]
    nets = {k:copy.deepcopy(ref).requires_grad_(True).train() for k in ARMS}
    opts = {k:torch.optim.AdamW(net.parameters(), lr=.00005, weight_decay=.01)
            for k,net in nets.items()}
    return ref, nets, opts


def update(nets, opts, batch, step):
    images,z,y,v = batch
    args = parent.inputs(images, z, v)["joint"]
    gold = F.avg_pool2d(y.float()[:,None], 2)[:,0]
    losses = {}
    for k,net in nets.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = .00005*(.55+.45*math.cos(math.pi*step/STEPS))
        opt.zero_grad(set_to_none=True)
        loss = balanced_objective(net(*args), gold, k)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


def save(path, nets, opts, step, cfg):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(step=step, config=cfg, models={k:m.state_dict() for k,m in nets.items()},
                    opts={k:o.state_dict() for k,o in opts.items()}), tmp)
    tmp.replace(path)


def restore(path, nets, opts, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    n = state["step"]
    require(state["config"] == cfg and 1 <= n <= STEPS and
            set(state["models"]) == set(state["opts"]) == set(ARMS), "Wrong checkpoint")
    for k,m in nets.items():
        m.load_state_dict(state["models"][k], strict=True)
        opt = opts[k]
        opt.load_state_dict(state["opts"][k])
        require(len(opt.state) == len(list(m.parameters())) and
                all(float(v["step"]) == n for v in opt.state.values()) and
                all(torch.isfinite(t).all() for t in m.state_dict().values()), "Incomplete optimizer or weights")
    return n


def train(rows, cfg):
    require(not (OUT/"inference.json").exists(), "Already frozen")
    _, nets, opts = initialize(rows)
    index,_ = parent.checked(rows)
    ckpt = OUT/"step.pt"
    start = restore(ckpt, nets, opts, cfg) if ckpt.exists() else 0
    width = len(rows)//BATCH
    require(len(rows) == 13200 and width*EPOCHS == STEPS, "Wrong train budget")
    for epoch in range(start//width, EPOCHS):
        # Reordering before indexing also gives each pair new deterministic crop coordinates.
        order = np.random.default_rng(SEED+epoch).permutation(len(rows))
        dataset = parent.Pairs([rows[i] for i in order], index, epoch)
        begin = max(0, start-epoch*width)
        loader = parent.DataLoader(dataset, sampler=range(begin*BATCH, len(rows)), batch_size=BATCH,
                                   num_workers=2, prefetch_factor=1)
        require(len(loader) == width-begin, "Invalid restart offset")
        for j,batch in enumerate(loader, begin):
            guard()
            step = epoch*width+j+1
            losses = update(nets, opts, batch, step)
            if step % 150 == 0:
                save(ckpt, nets, opts, step, cfg)
            if step == 1 or step % 25 == 0:
                write(OUT/"train.json", dict(n=step, total=STEPS, plan=cfg, loss=losses))
                print("step", step, STEPS, flush=True)
    require(restore(ckpt, nets, opts, cfg) == STEPS, "Incomplete training")
    write(OUT/"inference.json", dict(plan=cfg, steps=STEPS, weights=checksum(ckpt)))


def frozen(rows, cfg):
    meta,ckpt = OUT/"inference.json", OUT/"step.pt"
    require(parse(meta) == dict(plan=cfg, steps=STEPS, weights=checksum(ckpt)), "Unexpected checkpoint")
    ref,nets,opts = initialize(rows)
    require(restore(ckpt, nets, opts, cfg) == STEPS, "Not ready")
    return {"joint":ref, **{k:m.eval().requires_grad_(False) for k,m in nets.items()}}, checksum(meta)


def smoke(rows, cfg):
    from scripts.temporal_balance_eval import predict
    index,_ = parent.checked(rows)
    selected = []
    for side in (512,1024):
        selected.extend([r for r in rows if r["size"] == [side,side]][:BATCH])
    require(len(selected) == 2*BATCH, "Not enough native pairs")
    ds = parent.Pairs(selected, index, 0)
    a,b = list(parent.DataLoader(ds,batch_size=BATCH))
    ref,nets,opts = initialize(rows)
    require(all(torch.equal(t,ref.state_dict()[k]) for net in nets.values()
                for k,t in net.state_dict().items()), "Different initialization")
    update(nets, opts, a, 1)
    with TemporaryDirectory(dir=OUT) as td:
        ckpt = Path(td)/"step.pt"
        save(ckpt,nets,opts,1,cfg)
        other,n2,o2 = initialize(rows)
        require(restore(ckpt,n2,o2,cfg) == 1, "Restore failed")
        update(nets,opts,b,2)
        update(n2,o2,b,2)
        require(all(torch.equal(t,n2[k].state_dict()[p]) for k,m in nets.items()
                    for p,t in m.state_dict().items()), "Resume changed parameters")
    for model in nets.values():
        model.eval().requires_grad_(False)
    for row in selected[::BATCH]:
        key = parent.key(row)
        args = [torch.from_numpy(x)[None] for x in
                (np.stack(parent.rgb(parent.DATA,row)),parent.base.cache.load(row,index[0][key]),
                 parent.vision.load(row,index[1][key]))]
        models = dict(joint=ref,**nets)
        result = predict(models,*args)
        rev = predict(models,*[v.flip(1) for v in args])
        require(all(np.array_equal(result[k],rev[k]) and result[k].shape == tuple(row["size"])
                    for k in models), "Date symmetry or native geometry failed")
    write(OUT/"smoke.json",dict(plan=cfg,n=len(selected),resume=True,symmetric=True))
    print("Verified",len(selected),"training pairs, exact checkpoint continuation, both sizes",flush=True)


def main(action):
    torch.set_num_threads(8)
    require(__debug__ and action in ("prepare","train","verify"),"Unsupported action")
    config = plan()
    OUT.mkdir(exist_ok=True)
    with (OUT/"training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = OUT/"plan.json"
        if action == "prepare" and not path.exists():
            write(path, config)
        require(parse(path) == config, "Changed experiment")
        digest = checksum(path)
        rows = training("change")
        if action == "prepare":
            audit.panel()
            with serial_adam():
                smoke(rows,digest)
        else:
            require(parse(OUT/"smoke.json") == dict(plan=digest,n=16,resume=True,symmetric=True),
                    "Need successful test")
            if action == "train":
                with serial_adam():
                    train(rows,digest)
            else:
                print("Verified",frozen(rows,digest)[1],flush=True)
        print(action,digest,flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
