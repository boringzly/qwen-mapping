"""Diagnose shared errors of the frozen land candidates. No per-tile outputs."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import mask_limits as reference
from scripts.land_detail_audit import checked
from scripts.land_error_distance import BASE, BINS, palette, proximity
from scripts.map_data import DIGEST, SAT_SHA, ROOT, LABELS, key, target, training, validation, write
from scripts.night import checksum, parse, require
from scripts.vision_routes import guard


OUT = ROOT/"land-consensus"
PLAN = "bdcdbd65f2f8dfdfb3cfc96022232206d444c4463e9e84aea09515695d094591"
PRIOR = "8cc163116ac81e38b6599bfec5e0448b70905ca73ac36a15b6d3db5cb8404fbd"
ANCHOR = "to_center_boundary"


def plan():
    guard(OUT)
    src = reference.OUT
    require(checksum(src/"plan.json")==PLAN and checksum(src/"audit.json")==PRIOR
            and parse(src/"plan.json")==reference.plan()
            and parse(src/"checked.json")==dict(plan=PLAN,sha=PRIOR), "Changed or unchecked baseline")
    arms = parse(src/"audit.json")["land"]["arms"]
    require(len(arms)==len(set(arms))==15 and arms[:3]==list(BASE) and arms[2]==ANCHOR,
            "Unexpected panel of candidates")
    files = ("scripts/land_consensus.py","scripts/map_data.py","scripts/land_error_distance.py",
             "scripts/mask_limits.py","scripts/land_detail_audit.py")
    return dict(train=DIGEST,val=SAT_SHA,n=1000,unique=500,groups=79,labels=list(LABELS),
                anchor=ANCHOR,baseline=PRIOR,arms=arms,bins=list(BINS),diagnostic=True,
                code={p:checksum(Path(p)) for p in files})


def panel():
    """Read frozen masks in exactly the order of study 123."""
    tr = training("land")
    root,rows = validation("land",tr)
    grouped = defaultdict(list)
    for r in rows:
        grouped[key(r)].append(r)
    source = palette.source.OUT
    index = parse(source/"index.json")
    require(len(grouped)==500 and len(rows)==1000 and set(index)==set(grouped)
            and set(grouped).isdisjoint(map(key,tr)) and len({r["group"] for r in rows})==79,
            "Wrong validation panel")
    cfg = parse(reference.OUT/"plan.json")
    arms = parse(reference.OUT/"audit.json")["land"]["arms"]
    readers = [checked(m,m.build,m.STEPS,cfg["models"][m.OUT.name]["plan"])[0]
               for m in reference.MODELS]

    def read(tile):
        guard(OUT)
        f = source/(tile+".npz")
        require(checksum(f)==index[tile], "Changed base maps")
        with np.load(f,allow_pickle=False) as data:
            maps = {k:data[k] for k in BASE}
        for reader in readers:
            maps.update(reader(tile))
        x = np.stack([maps[k] for k in arms])
        require(x.shape==(15,512,512) and x.dtype==np.uint8 and x.max()<len(LABELS),"Invalid maps")
        a,b = grouped[tile]
        require(a["mask"]==b["mask"] and a["group"]==b["group"] and a["foreground"]!=b["foreground"],
                "Mismatched instructions")
        y = target(root,a)
        return x,y,(a["foreground"],b["foreground"])
    return grouped,read


def histogram(errors,near,codes):
    """Rows: distance to nearest support. Columns: other class including valid class zero."""
    z = codes[errors].astype(np.int64)
    require(not z.size or (0<=z.min() and z.max()<len(LABELS)), "Invalid category")
    if near is None:
        b = np.full_like(z,3)
    else:
        two,eight = near
        b = np.where(two[errors],0,np.where(eight[errors],1,2))
    return np.bincount(b*len(LABELS)+z,minlength=4*len(LABELS)).reshape(4,len(LABELS))


def diagnose(x,y,j):
    require(x.ndim==3 and len(x)>=3 and y.ndim==2 and x.shape[1:]==y.shape
            and 0<j<len(LABELS) and x.dtype==y.dtype==np.uint8 and x.max()<len(LABELS)
            and ((y<len(LABELS))|(y==255)).all(), "Invalid inputs")
    gold = y==j
    p = (x==j)&(y!=255)
    union = p.any(0)
    miss,extra = gold&~union,~gold&p.all(0)
    agree = (x==x[2]).all(0)
    near = proximity(union)
    counts = np.stack([histogram(miss,near,x[2]),histogram(miss&agree,near,x[2]),
                       histogram(extra,proximity(gold),y)])
    require(counts[0].sum()==miss.sum() and counts[1].sum()==(miss&agree).sum()
            and counts[2].sum()==extra.sum(), "Lost errors")
    return int(gold.sum()),counts


def aggregate(parts,j,row):
    n,h = zip(*parts)
    miss,same,extra = np.stack(h).sum(0)
    require(len(n)==100 and n.count(0)==20 and sum(n)==row["gold"] and
            int(miss.sum())==row["shared_fn"] and int(extra.sum())==row["shared_fp"]
            and np.all(same<=miss) and np.all(miss[:,j]==0) and np.all(extra[:,j]==0),
            "Baseline counts disagree")
    return dict(gold=sum(n),fn=miss.sum(1).tolist(),fp=extra.sum(1).tolist(),
                missed_as=miss.tolist(),unanimous_as=same.tolist(),false_from=extra.tolist())


def score():
    grouped,read = panel()
    old = parse(reference.OUT/"audit.json")["land"]["rows"]

    def one(tile):
        x,y,labels = read(tile)
        return {j:diagnose(x,y,j) for j in labels}

    parts = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(one,grouped),1):
            for j,v in result.items():
                parts[j].append(v)
            if i%100==0:
                print("Counted",i,flush=True)
    return {name:aggregate(parts[j],j,old[name]) for j,name in enumerate(LABELS[1:],1)}


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("prepare","score","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        path,audit = OUT/"plan.json",OUT/"audit.json"
        cfg = plan()
        if action=="prepare" and not path.exists():
            write(path,cfg)
        require(parse(path)==cfg,"Changed plan")
        print("Plan",checksum(path),flush=True)
        if action=="prepare":
            return
        report = dict(plan=checksum(path),rows=score(),**cfg)
        if action=="score" and not audit.exists():
            write(audit,report)
        require(parse(audit)==report and plan()==cfg,"Replay mismatch")
        if action=="check":
            write(OUT/"checked.json",dict(plan=checksum(path),sha=checksum(audit)))
        print(action,checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
