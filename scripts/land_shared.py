"""Shared class omissions across 25 frozen maps. No inference choices or per-image records saved."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import mask_limits as old, path_review as review, path_reader as reader
from scripts.map_data import ROOT, LABELS, DIGEST, SAT_SHA, key, target, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT/"land-overlap-25"
EARLY = "8cc163116ac81e38b6599bfec5e0448b70905ca73ac36a15b6d3db5cb8404fbd"
REVIEW = "7a69a1af7f771cc885ee9fa2d080120221a0a2848417c9f2f06556dc4c44c5e5"
READER = "44e82992b9f4de06ecfcc680802171662b2c4f0794567a361031cdef4997dd69"
COUNT = (15,22,25)


def guard():
    old.routes.guard(OUT)
    review.guard()
    reader.guard()


def plan():
    guard()
    require(parse(old.OUT/"plan.json")==old.plan() and checksum(old.OUT/"audit.json")==EARLY and
            parse(old.OUT/"checked.json")["sha"]==EARLY, "Wrong 15 maps")
    require(parse(review.OUT/"plan.json")==review.plan() and checksum(review.OUT/"audit.json")==REVIEW and
            checksum(review.OUT/"index.json")==parse(review.OUT/"audit.json")["index"],"Wrong seven maps")
    require(checksum(reader.OUT/"plan.json")==READER and parse(reader.OUT/"plan.json")==reader.plan(),
            "Different map code reader")
    for study,count in ((review,6),(reader,7)):
        lines = (study.OUT/"verified.sha256").read_text().splitlines()
        require(len(lines)==count and not (study.OUT/"stop").exists(),"Not sealed")
        for line in lines:
            digest,path = line.split()
            require(checksum(study.OUT/path)==digest,"Changed map file")
    files = ("scripts/land_shared.py","scripts/path_reader.py","scripts/path_review.py","scripts/mask_limits.py",
             "scripts/land_detail_audit.py","scripts/land_error_distance.py")
    return dict(train=DIGEST,val=SAT_SHA,early=EARLY,review=REVIEW,reader=checksum(reader.OUT/"audit.json"),
                reader_seal=checksum(reader.OUT/"verified.sha256"),n=1000,unique=500,groups=79,
                labels=list(LABELS),diagnostic=True,code={k:checksum(Path(k)) for k in files})


def sources():
    tr = training("land")
    root,rows = validation("land",tr)
    grouped = defaultdict(list)
    for r in rows:
        grouped[key(r)].append(r)
    source = old.dist.palette.source.OUT
    index = parse(source/"index.json")
    ref = parse(review.OUT/"index.json")
    require(len(rows)==1000 and len(grouped)==500 and set(grouped)==set(index)==set(ref) and
            set(grouped).isdisjoint(map(key,tr)) and len({r["group"] for r in rows})==79,"Incorrect grid")
    prior = parse(old.OUT/"audit.json")
    earlier = prior["land"]["arms"]
    base = parse(source/"audit.json")["rows"]
    scores = {k:base[k] for k in old.dist.BASE}
    readers = {}
    for m in old.MODELS:
        readers[m] = old.checked(m,m.build,m.STEPS,prior["models"][m.OUT.name]["plan"])[0]
        report = parse(m.OUT/"audit.json")
        for k in m.ARMS:
            if k in earlier:
                scores[k] = report["rows"][k]
    current = (review.BASE,review.HARD,review.SOFT,*review.DESIGN)
    stage = parse(review.OUT/"audit.json")["rows"]
    scores.update({k:stage[k] for k in current})
    arms = earlier+list(current)
    require(len(arms)==len(scores)==22 and set(scores)==set(arms),"Wrong source models")

    def get(tile):
        guard()
        path = source/(tile+".npz")
        require(checksum(path)==index[tile],"Different base map")
        with np.load(path,allow_pickle=False) as f:
            maps = {k:f[k] for k in old.dist.BASE}
        for read in readers.values():
            maps.update(read(tile))
        path = review.OUT/(tile+".npz")
        require(checksum(path)==ref[tile],"Different reviewed map")
        with np.load(path,allow_pickle=False) as f:
            maps.update({k:f[k] for k in current})
        return maps
    return root,grouped,arms,scores,get


def inspect(maps,y,j,baseline):
    g = y==j
    good = y!=255
    p = (maps==j)&good
    tp = np.count_nonzero(p&g,axis=(1,2))
    values = np.stack([tp,np.count_nonzero(p,axis=(1,2))-tp,int(g.sum())-tp],axis=1)
    failed = []
    for n in COUNT:
        miss = g&~p[:n].any(0)
        extra = ~g&p[:n].all(0)
        failed.append([int(miss.sum()),int(extra.sum())])
    # Only common errors at valid endpoints. Proximity uses the same grid and metric as 112.
    missed = old.dist.bins(miss,old.dist.proximity(p.any(0)))
    false = old.dist.bins(extra,old.dist.proximity(g))
    wrong = np.bincount(baseline[miss],minlength=len(LABELS))
    actual = np.bincount(y[extra],minlength=len(LABELS))
    same = np.bincount(baseline[(maps==baseline).all(0)&miss],minlength=len(LABELS))
    return values,np.asarray(failed,np.int64),np.asarray([missed,false]),np.stack([wrong,actual]),same


def summary(samples,ref,arms,label,prior):
    v,fail,bins,rivals,same = [np.stack(x) for x in zip(*samples,strict=True)]
    g = v[:,0,0]+v[:,0,2]
    total = int(g.sum())
    require(len(samples)==100 and (g==0).sum()==20 and total==prior["gold"],"Different classes")
    for i,k in enumerate(arms):
        before = ref[k]["counts"][label]
        require(v[:,i].sum(0).tolist()==[before[n] for n in ("tp","fp","fn")] and
                int(v[g==0,i,1].sum())==before["empty_fp"],"Changed archived predictions")
    rows = []
    for i,n in enumerate(COUNT):
        whole = old.limits(v[:,:n])
        fn,fp = map(int,fail[:,i].sum(0))
        pixel = (total-fn)/(total+fp)
        require(whole["mask"]<=pixel and whole["common_misses"]==int(((g>0)&(g==fail[:,i,0])).sum()),
                "Bad simultaneous errors")
        if not i:
            require(whole==prior["all"] and pixel==prior["pixel"] and
                    (fn,fp)==(prior["shared_fn"],prior["shared_fp"]),"Different original ceiling")
        else:
            last = rows[-1]
            require(last["pixel"]<=pixel and last["whole"]["mask"]<=whole["mask"] and
                    np.all(fail[:,i]<=fail[:,i-1]),"Nested ceiling decreased")
        rows.append(dict(n=n,whole=whole,pixel=pixel,fn=fn,fp=fp))
    distances = bins.sum(0)
    confused = rivals.sum(0)
    require(distances.sum(1).tolist()==confused.sum(1).tolist()==[fn,fp] and same.sum()<=fn,
            "Unaccounted common errors")
    a,b,c = v[:,arms.index("local_hard")].sum(0)
    unanimous = same.sum(0)
    require(np.all(unanimous<=confused[0]),"Unanimous errors exceed observed errors")
    return dict(stages=rows,gold=total,observed=float(a/(a+b+c)),same=int(same.sum()),
                unanimous=unanimous.tolist(),
                distance=distances.tolist(),confusion=confused.tolist())


def score():
    root,grouped,arms,scores,get = sources()
    read = old.checked(reader,reader.build,reader.STEPS,READER)[0]
    more = parse(reader.OUT/"audit.json")["rows"]
    scores.update({k:more[k] for k in reader.ARMS})
    arms.extend(reader.ARMS)
    require(len(set(arms))==len(arms)==25,"Duplicate arm")

    def one(tile):
        maps = {**get(tile),**read(tile)}
        x = np.stack([maps[k] for k in arms])
        require(x.shape==(25,512,512) and x.dtype==np.uint8 and x.max()<len(LABELS),"Invalid prediction")
        a,b = grouped[tile]
        require(a["mask"]==b["mask"] and a["group"]==b["group"] and a["foreground"]!=b["foreground"],
                "Mismatched prompts")
        y = target(root,a)
        return {r["foreground"]:inspect(x,y,r["foreground"],maps["local_hard"]) for r in (a,b)}

    counts = defaultdict(list)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,sample in enumerate(pool.map(one,grouped),1):
            for j,item in sample.items():
                counts[j].append(item)
            if i%100==0:
                print("Recounted",i,flush=True)
    original = parse(old.OUT/"audit.json")["land"]
    rows = {k:summary(counts[j],scores,arms,k,original["rows"][k]) for j,k in enumerate(LABELS[1:],1)}
    focus = [rows[k] for k in LABELS[1:8]]
    macro = [dict(n=n,whole=sum(v["stages"][i]["whole"]["mask"] for v in focus)/7,
                  pixel=sum(v["stages"][i]["pixel"] for v in focus)/7) for i,n in enumerate(COUNT)]
    observed = sum(v["observed"] for v in focus)/7
    require(macro[0]["pixel"]==original["pixel"] and abs(observed-scores["local_hard"]["seven"][0])<1e-10,
            "Wrong seven-class panel")
    return dict(arms=arms,rows=rows,macro=macro,observed=observed)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("preflight","score","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if action=="preflight":
            guard()
            require(old.plan()==parse(old.OUT/"plan.json") and reader.plan()==parse(reader.OUT/"plan.json")
                    and review.plan()==parse(review.OUT/"plan.json"),"Incompatible sources")
            _,grouped,arms,_,get = sources()
            require(set(arms)<=set(get(next(iter(grouped)))),"Missing maps")
            print("Verified 22 input maps and reader plan")
            return
        cfg = plan()
        path,audit = OUT/"plan.json",OUT/"audit.json"
        if action=="score" and not path.exists():
            write(path,cfg)
        require(cfg==parse(path),"Different analysis")
        result = dict(**cfg,plan=checksum(path),**score())
        require(cfg==plan(),"Changed inputs")
        if action=="score" and not audit.exists():
            write(audit,result)
        require(result==parse(audit),"Recount differs")
        if action=="check":
            write(OUT/"checked.json",dict(plan=checksum(path),sha=checksum(audit)))
        print(action,checksum(path),checksum(audit),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
