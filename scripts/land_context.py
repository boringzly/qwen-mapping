"""Test local and regional priors on the exact frozen centered map model."""
from contextlib import redirect_stdout
import copy
import fcntl
from io import StringIO
from itertools import combinations
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from qwen_rs.land_context import LandContext, area_loss, SCALES
from scripts import centered_land_predict as centered, land_registration as reg, land_sam_features as dense, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT / "land-context-v2"
DESIGN = {"cell_only": (False, 0.), "region_pool": (True, 0.), "region_area": (True, .30)}
ARMS = tuple(DESIGN)
EPOCHS, STEPS, BATCH = reg.EPOCHS, reg.STEPS, reg.BATCH
REFERENCE = "405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee"
PARENT = centered.PLAN


def guard():
    reg.guard()
    require(not (OUT/"stop").exists() and not (ROOT.parent/"transfer-v1"/"stop").exists()
            and shutil.disk_usage(OUT).free > 300 * 1024**3, "Paused or low disk")


def build(name):
    return LandContext(DESIGN[name][0])


def plan():
    cfg = reg.plan()
    require(cfg == parse(reg.OUT/"plan.json") and checksum(reg.OUT/"plan.json") == PARENT
            and checksum(reg.OUT/"audit.json") == REFERENCE and checksum(reg.OUT/"epoch.pt") == centered.WEIGHTS,
            "Different training source")
    code = {p:checksum(Path(p)) for p in ("scripts/land_context.py", "qwen_rs/land_context.py",
            "scripts/run_land_context.sh", "scripts/centered_land_predict.py",
            "scripts/land_detail_audit.py", "qwen_rs/land_offsets.py")}
    return dict(cfg, arms=list(ARMS), design={k:list(v) for k,v in DESIGN.items()},
                reference=REFERENCE, source=centered.WEIGHTS, parent=PARENT, init="zero residual",
                frozen=centered.ARM, scales=list(SCALES), params=sum(p.numel() for p in build(ARMS[0]).parameters()),
                code={**cfg["code"], **code})


def initialize():
    torch.manual_seed(reg.SEED)
    first = build(ARMS[0]).to(memory_format=torch.channels_last)
    models = {k:copy.deepcopy(first) for k in ARMS}
    for k,m in models.items():
        m.pooled = DESIGN[k][0]
    opts = {k:torch.optim.AdamW(m.parameters(), lr=dense.LR, weight_decay=.01) for k,m in models.items()}
    return models,opts


def status(stage,n,total,**extra):
    guard()
    write(OUT/"status.json", dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**extra))
    print(stage,n,total,flush=True)


def update(base, models, opts, batch, step):
    x,z,q,y,s = batch
    q = q.float().contiguous(memory_format=torch.channels_last)
    s = s.float().contiguous(memory_format=torch.channels_last)
    z = z.float()
    with torch.no_grad():
        frozen = base(x,z,q,s)
        hist = dense.detail.histogram(y)
    losses = {}
    for k,model in models.items():
        opt = opts[k]
        opt.param_groups[0]["lr"] = dense.LR*min(1.,step/100)*(.05+.95*(1+math.cos(math.pi*step/STEPS))/2)
        opt.zero_grad(set_to_none=True)
        pred, areas = model(frozen,q,s,z)
        if step == 1:
            require(torch.equal(pred, frozen), "Residual changed initial predictions")
        loss = dense.parent.objective(pred,hist,"both")
        weight = DESIGN[k][1]
        if weight:
            loss = loss + weight*area_loss(areas,hist)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses[k] = float(loss.detach())
    return losses


@torch.inference_mode()
def decode(base, models, x, z, q, s):
    frozen = base(x,z,q,s)
    output = {}
    for k,m in models.items():
        logits,_ = m(frozen,q,s,z)
        require(logits.shape == (1,11,256,256) and torch.isfinite(logits).all(), "Invalid logits")
        output[k] = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
    return output


class Forecast(dense.Forecast):
    def __init__(self,nets,root):
        super().__init__(nets,root)
        self.frozen = centered.load_model()

    def __call__(self,images):
        return decode(self.frozen,self.nets,*self.features(images))


def load_state(path,models,opts,cfg,binding):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["plan"] == cfg and state["cache"] == binding and
            set(state["models"]) == set(state["opts"]) == set(models) == set(opts), "Mismatched model")
    for k in models:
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
    require(binding==parse(dense.OUT/"audit.json")["cache"], "Different training features")
    models,opts = initialize()
    base = centered.load_model()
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
            order = np.random.default_rng(reg.SEED+ep).permutation(len(rows))
            if smoke:
                order = sorted(order,key=lambda i:not index[key(rows[i])]["accepted"])[:2*BATCH]
            ds = reg.Inputs(rows,order,index,cfg["center"])
            batches = DataLoader(ds,batch_size=BATCH,num_workers=0 if smoke else 3)
            require(len(batches)==(2 if smoke else STEPS//EPOCHS), "Unexpected steps")
            for i,(x,z,q,ys,s) in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                require(torch.equal(ys[:,0]==255,ys[:,2]==255), "Unequal label support")
                if smoke:
                    require((ys[:,0]!=ys[:,2]).any(), "Missing corrected labels")
                loss = update(base,models,opts,(x,z,q,ys[:,2].contiguous(),s),step)
                if smoke and step == 1:
                    require(loss["cell_only"] == loss["region_pool"] < loss["region_area"], "Inactive supervision")
                if not smoke and (step==1 or step%50==0 or i+1==len(batches)):
                    status("train",step,STEPS,loss=loss)
            state = dict(plan=cfg,cache=binding,epoch=ep+1,steps=step,
                         models={k:m.state_dict() for k,m in models.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if smoke:
                for k,m in models.items():
                    require(m.fuse[-1].weight.detach().abs().sum()>0 and
                            m.project[1].weight.grad.abs().sum()>0, "Inactive residual")
                    m.eval()
                require(not base.training and all(p.grad is None for p in base.parameters()), "Parent unfrozen")
                sample = (x[:1],z[:1].float(),q[:1].float(),s[:1].float())
                maps = decode(base,models,*sample)
                with TemporaryDirectory() as tmp:
                    saved = Path(tmp)/"fixture.pt"
                    torch.save(state,saved)
                    fresh,optimizers = initialize()
                    require(load_state(saved,fresh,optimizers,cfg,binding)==(1,2), "Reload failed")
                    for k in ARMS:
                        torch.testing.assert_close(fresh[k].state_dict(),models[k].state_dict(),rtol=0,atol=0)
                        fresh[k].eval()
                    reloaded = decode(base,fresh,*sample)
                    require(all(np.array_equal(maps[k],reloaded[k]) for k in ARMS), "Predictions changed")
                print("Frozen base, region loss, gradients, reload and maps verified",flush=True)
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
    cache = dense.sealed(training("land"))[1]
    require(torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)["cache"] == cache,
            "Changed feature cache")

    def maps(tile):
        guard()
        return dict(new(tile),to_center=old(tile)["to_center"])

    pairs = list(combinations(["tiles","to_center",*ARMS],2))
    report = compare_maps(OUT,root,rows,{"to_center":prior["to_center"],**arms},maps,pairs)
    require(report["rows"]["to_center"] == parse(reg.OUT/"audit.json")["rows"]["to_center"]
            and len(report["effects"]) == len(pairs) == 10, "Changed control")
    report.update(reference=REFERENCE, source=centered.WEIGHTS, offsets=reg.OFFSET_AUDIT, cache=cache,
                  plan=checksum(OUT/"plan.json"))
    gallery(rows,new,ARMS,report,dest/"private-gallery.json")
    report["gallery"] = checksum(dest/"private-gallery.json")
    write(dest/"audit.json",report)


def main(task):
    torch.set_num_threads(dense.cache.THREADS)
    require(__debug__ and task in ("prepare","run","check") and not torch.cuda.is_available(),"CPU only")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        rows = training("land")
        root,val = validation("land",rows)
        require(set(map(key,rows)).isdisjoint(map(key,val)), "Tile overlap")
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
