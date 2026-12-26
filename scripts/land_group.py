"""A matched test of relative offsets from other training tiles in the same spatial group."""
from contextlib import redirect_stdout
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

from qwen_rs.land_offsets import move_labels
from scripts import land_peers as peers, land_registration as reg, land_sam_features as dense, land_trial
from scripts.aligned_audit import compare_maps
from scripts.cpu_adam import serial_adam
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import ROOT, DIGEST, SAT_SHA, key, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-group"
ARMS = ("own_only", "peer_tight", "peer_all")
REFERENCE = "405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee"
PARENT = "8a263250865aa3dff9c3e47bba3415a37e1303819b4edcdb221c7baf827f10c7"
PEERS = "c80b4571c6f2934e1760269d3110b792012629f789b1af53278bfb7b218a32bc"
BATCH, EPOCHS, STEPS = reg.BATCH, reg.EPOCHS, reg.STEPS


def guard():
    reg.guard()
    require(not (OUT/"stop").exists() and not (peers.OUT/"stop").exists()
            and shutil.disk_usage(OUT).free > 300 * 1024**3, "Paused or low disk")


def build(name):
    require(name in ARMS, "Unknown group policy")
    return dense.build("dual")


def plan():
    base = reg.plan()
    stats = parse(peers.OUT/"audit.json")
    require(parse(reg.OUT/"plan.json") == base and checksum(reg.OUT/"plan.json") == PARENT and
            checksum(reg.OUT/"audit.json") == REFERENCE and checksum(peers.OUT/"audit.json") == PEERS and
            parse(peers.OUT/"checked.json") == dict(audit=PEERS,train=DIGEST) and
            stats["source"] == reg.OFFSET_AUDIT and stats["index"] == reg.OFFSET_INDEX and
            all(checksum(Path(p)) == h for p,h in stats["code"].items()), "Changed source")
    weak = stats["strata"]
    require(all(weak[k]["interval"][0] > 0 for k in ("weak_tight","weak_loose")),
            "No training evidence to extend beyond current offsets")
    code = {p:checksum(Path(p)) for p in ("scripts/land_group.py","scripts/run_land_group.sh",
                                          "qwen_rs/land_offsets.py","scripts/land_detail_audit.py")}
    return dict(base, arms=list(ARMS), reference=REFERENCE, parent=PARENT, peers=PEERS,
                extra=[0,weak["weak_tight"]["moved"],weak["weak"]["moved"]],
                code={**base["code"], **stats["code"], **code})


def extra_offsets(index, proposals):
    extra = {}
    for k,p in proposals.items():
        if index[k]["accepted"] or not index[k]["eligible"] or p["anchor"] == p["offset"]:
            continue
        d = tuple(a-b for a,b in zip(p["offset"],p["anchor"],strict=True))
        extra[k] = (p["tight"], d)
    return extra


def masks(y, item, center, extra):
    if extra is None:
        # Retain exactly the original common support and centered target for accepted tiles.
        base = reg.labels(y,item,center)[2] if item["accepted"] else y
        return np.stack((base,base,base))
    require(item["eligible"] and not item["accepted"], "Invalid training correction")
    tight, offset = extra
    shifted = move_labels(y,offset)
    out = np.stack((y,shifted if tight else y,shifted))
    out[:,(y==255)|(shifted==255)] = 255
    return out


class Inputs(dense.Inputs):
    def __init__(self,rows,order,index,center,extra):
        features,_ = dense.sealed(rows)
        super().__init__(rows,dense.fusion.index(rows),order,features)
        self.index,self.center,self.extra = index,center,extra

    def __getitem__(self,j):
        k = key(self.rows[int(self.ids[j])])
        x,z,q,y,s = super().__getitem__(j)
        return x,z,q,masks(y,self.index[k],self.center,self.extra.get(k)),s


def initialize():
    models,opts = reg.initialize()
    return dict(zip(ARMS,models.values(),strict=True)),dict(zip(ARMS,opts.values(),strict=True))


def status(stage,n,total,**kw):
    guard()
    write(OUT/"status.json",dict(stage=stage,n=n,total=total,plan=checksum(OUT/"plan.json"),
                                  train=DIGEST,val=SAT_SHA,**kw))
    print(stage,n,total,flush=True)


def restore(path,cfg,cache,nets,opts):
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["plan"] == cfg and state["cache"] == cache and
            set(state["models"]) == set(state["opts"]) == set(ARMS), "Foreign state")
    for k,m in nets.items():
        m.load_state_dict(state["models"][k],strict=True)
        opts[k].load_state_dict(state["opts"][k])
        values = list(opts[k].state.values())
        require(len(values) == len(list(m.parameters())) and
                all(float(t["step"]) == state["steps"] for t in values), "Bad optimizer state")
    return state["epoch"],state["steps"]


def train(rows,cfg,smoke=False):
    index = parse(reg.scan.OUT/"private-index.json")
    extra = extra_offsets(index,peers.predict(rows,index))
    require(len(rows) == len(index) == 9100 and set(map(key,rows)) == set(index) and
            cfg["extra"] == [0,sum(t for t,_ in extra.values()),len(extra)], "Changed training rows")
    cache = dense.sealed(rows)[1]
    require(cache == parse(dense.OUT/"audit.json")["cache"], "Changed training cache")
    nets,opts = initialize()
    path,marker = OUT/"epoch.pt",OUT/"inference.json"
    first = 0
    if not smoke and marker.exists():
        require(parse(marker) == dict(weights=checksum(path),plan=checksum(OUT/"plan.json")), "Freeze changed")
    if not smoke and path.exists():
        first,done = restore(path,cfg,cache,nets,opts)
        require(1 <= first <= EPOCHS and done == first*(STEPS//EPOCHS) and
                (not marker.exists() or first == EPOCHS), "Wrong epoch")
    with serial_adam():
        for ep in range(first,EPOCHS):
            order = np.random.default_rng(reg.SEED+ep).permutation(len(rows))
            if smoke:
                buckets = {True:[],False:[]}
                for i in order:
                    k = key(rows[i])
                    if k in extra:
                        buckets[extra[k][0]].append(i)
                order = buckets[True][:BATCH] + buckets[False][:BATCH]
            ds = Inputs(rows,order,index,cfg["center"],extra)
            batches = DataLoader(ds,batch_size=BATCH,num_workers=0 if smoke else 3)
            require(len(batches) == (2 if smoke else STEPS//EPOCHS), "Wrong batch count")
            for i,(x,z,q,ys,s) in enumerate(batches):
                guard()
                step = ep*len(batches)+i+1
                require(torch.equal(ys==255,(ys[:,:1]==255).expand_as(ys)), "Unequal support")
                if smoke:
                    require(torch.equal(ys[:,1],ys[:,2 if i==0 else 0]) and (ys[:,0]!=ys[:,2]).any(),
                            "Wrong peer policy")
                losses = {}
                for j,k in enumerate(ARMS):
                    losses.update(dense.update({k:nets[k]},opts,(x,z,q,ys[:,j].contiguous(),s),step))
                if smoke and i == 0:
                    require(losses["own_only"] != losses["peer_tight"] == losses["peer_all"],
                            "Unexpected initial losses")
                if not smoke and (step==1 or step%50==0 or i+1==len(batches)):
                    status("train",step,STEPS,loss=losses)
            state = dict(epoch=ep+1,steps=step,plan=cfg,cache=cache,
                         models={k:m.state_dict() for k,m in nets.items()},
                         opts={k:o.state_dict() for k,o in opts.items()})
            if smoke:
                with TemporaryDirectory() as tmp:
                    file = Path(tmp)/"test.pt"
                    torch.save(state,file)
                    models,optim = initialize()
                    require(restore(file,cfg,cache,models,optim) == (1,2), "Reload failed")
                    for k,m in nets.items():
                        torch.testing.assert_close(m.state_dict(),models[k].state_dict(),rtol=0,atol=0)
                print("Training support, both policies, gradients and reload verified",flush=True)
                return
            temp = path.with_suffix(".tmp")
            torch.save(state,temp)
            temp.replace(path)
    if not marker.exists():
        write(marker,dict(weights=checksum(path),plan=checksum(OUT/"plan.json")))
    return nets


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
    report.update(reference=REFERENCE, peers=PEERS, offsets=reg.OFFSET_AUDIT, cache=cache,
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
        print("Plan",checksum(path),cfg["params"],cfg["extra"],flush=True)
        fixture = dict(plan=checksum(path), n=2*BATCH)
        if task=="prepare" and not (OUT/"smoke.json").exists():
            train(rows,cfg,smoke=True)
            write(OUT/"smoke.json",fixture)
        require(parse(OUT/"smoke.json")==fixture, "Missing training-only smoke")
        if task=="run" and not (OUT/"audit.json").exists():
            if not (OUT/"status.json").exists() or parse(OUT/"status.json")["stage"]!="complete":
                nets = train(rows,cfg)
                land_trial.evaluate(nets,root,val,OUT,dense.Forecast(nets,root),guard,status)
            audit(root,val,OUT)
        if task=="check":
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                audit(root,val,Path(tmp))
                for name in ("private-gallery.json","audit.json"):
                    require(checksum(Path(tmp)/name)==checksum(OUT/name), "Replay differs")
            print("Replayed",checksum(OUT/"audit.json"),flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
