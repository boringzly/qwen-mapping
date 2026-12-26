"""Cross training-label centering with learned spatial sampling on exactly matched valid pixels."""
from contextlib import redirect_stdout
import copy
import fcntl
from io import StringIO
from itertools import combinations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts import land_mixer as mix, land_registration as reg, land_sam_features as dense, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT / "land-cross"
# reg.Inputs returns original, RGB-shifted and centered labels on their common support.
DESIGN = {"raw_fixed": ("mix_fixed", 0), "raw_local": ("mix_local", 0),
          "center_fixed": ("mix_fixed", 2), "center_local": ("mix_local", 2)}
ARMS = tuple(DESIGN)
EPOCHS, STEPS = mix.EPOCHS, mix.STEPS
REFERENCE = "405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee"
PARENT = "8a263250865aa3dff9c3e47bba3415a37e1303819b4edcdb221c7baf827f10c7"
MIXER = "ef8fd0cc1b458fa7673aeafa32b958d9422af70df8c629665049f44e8989d965"


def guard():
    mix.guard()
    reg.guard()
    require(not (OUT/"stop").exists(), "Paused")


def build(name):
    return mix.build(DESIGN[name][0])


def plan():
    cfg, old = mix.plan(), reg.plan()
    require(cfg == parse(mix.OUT/"plan.json") and checksum(mix.OUT/"audit.json") == MIXER and
            old == parse(reg.OUT/"plan.json") and checksum(reg.OUT/"plan.json") == PARENT and
            checksum(reg.OUT/"audit.json") == REFERENCE and old["reference"] == cfg["reference"] and
            (EPOCHS, STEPS, mix.BATCH, mix.SEED) == (reg.EPOCHS, reg.STEPS, reg.BATCH, reg.SEED),
            "Changed reference or training budget")
    code = {p:checksum(Path(p)) for p in ("scripts/land_cross.py", "scripts/run_land_cross.sh",
                                        "scripts/land_offsets.py", "qwen_rs/land_offsets.py")}
    return dict(cfg, arms=list(ARMS), design={k:list(v) for k,v in DESIGN.items()},
                reference=REFERENCE, mixer=MIXER, labels="intersection", parent=PARENT,
                center=old["center"], offsets=old["offsets"], index=old["index"],
                code={**old["code"], **cfg["code"], **code})


def initialize():
    nets, _ = mix.initialize()
    models = {k:copy.deepcopy(nets[mode]) for k,(mode,_) in DESIGN.items()}
    opts = {k:torch.optim.AdamW(m.parameters(), lr=dense.LR, weight_decay=.01) for k,m in models.items()}
    return models,opts


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json", dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def load_state(path,models,opts,cfg,binding):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["plan"] == cfg and state["cache"] == binding and
            set(state["models"]) == set(state["opts"]) == set(ARMS), "Mismatched model")
    for k in ARMS:
        models[k].load_state_dict(state["models"][k],strict=True)
        opts[k].load_state_dict(state["opts"][k])
        states = list(opts[k].state.values())
        require(len(states)==len(list(models[k].parameters())) and
                all(float(v["step"])==state["steps"] for v in states), "Incomplete optimizer")
    return state["epoch"],state["steps"]


def train(rows,cfg,smoke=False):
    index = parse(reg.scan.OUT/"private-index.json")
    require(len(rows)==len(index)==9100 and set(map(key,rows))==set(index) and
            all(r["split"]=="train" for r in rows) and sum(v["accepted"] for v in index.values())==3177,
            "Not the original training population")
    binding = dense.sealed(rows)[1]
    require(binding==parse(mix.OUT/"audit.json")["cache"], "Different training features")
    models,opts = initialize()
    first = 0
    path,marker = OUT/"epoch.pt",OUT/"inference.json"
    if not smoke and marker.exists():
        require(parse(marker)==dict(weights=checksum(path),plan=checksum(OUT/"plan.json")), "Changed freeze")
    if not smoke and path.exists():
        first,done = load_state(path,models,opts,cfg,binding)
        require(1<=first<=EPOCHS and done==first*(STEPS//EPOCHS) and
                (not marker.exists() or first==EPOCHS), "Invalid epoch")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(mix.SEED+ep).permutation(len(rows))
            if smoke:
                order = sorted(order,key=lambda i:not index[key(rows[i])]["accepted"])[:2*mix.BATCH]
            ds = reg.Inputs(rows,order,index,cfg["center"])
            batches = DataLoader(ds,batch_size=mix.BATCH,num_workers=0 if smoke else 3)
            require(len(batches)==(2 if smoke else STEPS//EPOCHS), "Unexpected steps")
            for i,(x,z,q,ys,s) in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                require(torch.equal(ys[:,0]==255,ys[:,2]==255), "Unequal label support")
                if smoke:
                    require((ys[:,0]!=ys[:,2]).any(), "Missing corrected labels")
                loss = {}
                for j in (0,2):
                    keys = [k for k,(_,label) in DESIGN.items() if label==j]
                    loss.update(dense.update({k:models[k] for k in keys},opts,
                                             (x,z,q,ys[:,j].contiguous(),s),step))
                if smoke:
                    if step==1:
                        require(loss["raw_fixed"]==loss["raw_local"] and
                                loss["center_fixed"]==loss["center_local"], "Initial predictions differ")
                    require(loss["raw_fixed"]!=loss["center_fixed"], "Label branch inactive")
                elif step==1 or step%50==0 or i+1==len(batches):
                    status("train",step,STEPS,loss=loss)
            state = dict(plan=cfg,cache=binding,epoch=ep+1,steps=step,
                         models={k:m.state_dict() for k,m in models.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if smoke:
                for k,m in models.items():
                    head = m.mix[-1].weight.detach()
                    require(head[:32].abs().sum()>0 and bool(head[32:].abs().sum()>0)==k.endswith("_local"),
                            "Wrong sampling gradient")
                with TemporaryDirectory() as tmp:
                    saved = Path(tmp)/"fixture.pt"
                    torch.save(state,saved)
                    fresh,optimizers = initialize()
                    require(load_state(saved,fresh,optimizers,cfg,binding)==(1,2), "Reload failed")
                    for k in ARMS:
                        torch.testing.assert_close(fresh[k].state_dict(),models[k].state_dict(),rtol=0,atol=0)
                print("Matched labels, gradients, optimizer and reload verified",flush=True)
                return
            temp = path.with_suffix(".tmp")
            torch.save(state,temp)
            temp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return models


def audit(root,rows,dest):
    torch.set_num_threads(2)
    old,prior = checked(reg,reg.build,STEPS,PARENT)
    new,arms = checked(sys.modules[__name__],build,STEPS,checksum(OUT/"plan.json"))
    binding = dense.sealed(training("land"))[1]
    require(torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)["cache"]==binding,
            "Training cache drift")
    controls = {k:prior[k] for k in ("same_area","to_center")}

    def maps(tile):
        guard()
        previous = old(tile)
        return {**{k:previous[k] for k in controls},**new(tile)}

    pairs = list(combinations(["tiles",*controls,*arms],2))
    report = compare_maps(OUT,root,rows,{**controls,**arms},maps,pairs)
    previous = parse(reg.OUT/"audit.json")
    require(all(report["rows"][k]==previous["rows"][k] for k in controls) and
            len(report["effects"])==len(pairs)==21, "Reference changed")
    report.update(reference=REFERENCE,mixer=MIXER,offsets=reg.OFFSET_AUDIT,cache=binding,
                  plan=checksum(OUT/"plan.json"))
    gallery(rows,new,ARMS,report,dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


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
        fixture = dict(plan=checksum(path), n=2*mix.BATCH)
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
