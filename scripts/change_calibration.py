"""Matched in-sample and disjoint training predictions for false-alarm filters."""
from collections import Counter, defaultdict
import fcntl
import hashlib
from pathlib import Path
import random
import sys

import numpy as np
import torch

from scripts import change_screen as screen, change_screen_precision as precision
from scripts.change_dispatch_audit import REF, records, decisions
from scripts.map_data import ROOT, DIGEST, CD_SHA, key, training, validation, rgb, target, write
from scripts.map_specialist import score_change
from scripts.night import require, parse, checksum, read
from scripts.night_analysis import paired_iou
from scripts.prepare_change import indexed, instruction
from scripts.ratio_data import COUNTS
from scripts.rescue import BASELINE, LIMITS
from scripts.scale_change_audit import transitions
from scripts.sunday_changes import FULL, band


OUT = ROOT/"cd-calibration"
SOURCE = Path("/data/cd-full-v1")
MODES = ("seen","fresh")
PARTS = 3
SIZE = 13200
SEED = 122611
CONTROL = "93e284e951782a6b48cd7273d7e8eb72c3fe098a8c12bd11130557bb46b6abce"
DISPATCH = "6cdb3aceb697ccbda66beb08c753e4f5f14d6b7713b47d90d0dba838f24dcc48"


def guard():
    screen.guard()
    require(not (OUT/"stop").exists(),"Calibration paused")


def select():
    manifest = SOURCE/"instructions_train.jsonl"
    require(checksum(manifest)==FULL, "Training pool changed")
    known = training("change")
    seen = {r["id"] for r in known}
    released = {r["id"]:r for r in read(manifest) if r.get("dataset")=="cd"}
    require(len(released)==200190 and len(seen)==SIZE and seen<=released.keys(),"Different training IDs")
    pool, original = defaultdict(list), {}
    for row in indexed(SOURCE/"change","train",COUNTS["train"]):
        if "error" in row:
            continue
        r = instruction(row,"train","train")
        if r["id"] not in released:
            continue
        require(r==released.pop(r["id"]), "Changed training metadata")
        item = dict(row=r,hashes=row["hashes"],label=row["label_hash"],positive=row["pixels"],band=band(row))
        if r["id"] in seen:
            original[r["id"]] = item
        else:
            pool[tuple(r["size"]),item["band"]].append(item)
    require(not released and len(original)==SIZE, "Incomplete index")
    rng = random.Random(SEED)
    for entries in pool.values():
        rng.shuffle(entries)
    old = [original[r["id"]] for r in known]
    require(all(key(r)==key(x["row"]) and r["mask"]==x["row"]["mask"] for r,x in zip(known,old,strict=True)),
            "Different specialist training data")
    other = [pool[tuple(x["row"]["size"]),x["band"]].pop() for x in old]
    return dict(seen=old,fresh=other)


def check_split(groups,held):
    items = groups["seen"]+groups["fresh"]
    require(all(len(groups[k])==SIZE for k in MODES) and
            all(v["row"]["split"]=="train" and v["row"]["dataset"]=="cd" for v in items),
            "Training manifest only")
    require(len({h for x in items for h in x["hashes"]})==4*SIZE and
            len({x["row"]["group"] for x in items}|held)==2*SIZE+len(held),
            "Repeated group or date across training pools, or held-out group")
    for a,b in zip(groups["seen"],groups["fresh"],strict=True):
        require(a["band"]==b["band"] and a["row"]["size"]==b["row"]["size"],"Unmatched area or grid")
    require(Counter(x["band"] for x in groups["fresh"])=={0:7200,1:1440,2:2760,3:1800},
            "Unexpected area mix")


def plan():
    require(precision.protocol()==parse(screen.OUT/"precision.json") and
            checksum(screen.OUT/"scores.json")==CONTROL and
            checksum(ROOT/"cd-dispatch/scores.json")==DISPATCH,"Changed control")
    return dict(control=CONTROL,dispatch=DISPATCH,pool=FULL,train=DIGEST,val=CD_SHA,
                split=checksum(OUT/"pairs.json"),source=screen.WEIGHT,seed=SEED,
                train_n=SIZE,n=22248,parts=PARTS,modes=list(MODES),models=list(screen.MODELS),
                fit=screen.ARGS,cutoff=.5,precision="cpu bfloat16, raw logit >= 0",
                code={f:checksum(Path(f)) for f in ("scripts/change_calibration.py",
                  "scripts/change_dispatch_audit.py","qwen_rs/change_dispatch.py",
                  "scripts/change_screen_precision.py","scripts/scale_change_audit.py",
                  "scripts/night_analysis.py","scripts/rescue.py")})


@torch.inference_mode()
def forward(net,images):
    pair = torch.from_numpy(np.stack(images))[None].permute(0,1,4,2,3)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        z = net(pair)[0,0]
    return precision.quantize(z)[0]


def extract(item,net,i):
    r = item["row"]
    require(r["split"]=="train" and r["task"]=="change","Attempt to train outside training split")
    images = rgb(SOURCE,r)
    y = target(SOURCE,r)
    require([hashlib.sha256(im.tobytes()).hexdigest() for im in images]==item["hashes"] and
            hashlib.sha256((y*255).tobytes()).hexdigest()==item["label"] and
            int(y.sum())==item["positive"],"Different training pixels")
    score = forward(net,images)
    c = screen.candidate(score,images)
    return None if c is None else screen.examples(c,y,screen.SEED+i)


def blocks(part,n,step):
    ids = list(range(part,n,PARTS))
    for j in range(0,len(ids),step):
        yield f"{part}-{j:05d}",ids[j:j+step]


def progress(stage,part,n,digest):
    write(OUT/f"{stage}{part}.json",dict(plan=digest,n=n))


def features(groups,part,digest):
    net = None
    n = 0
    for code,ids in blocks(part,SIZE,64):
        for k in MODES:
            guard()
            path = OUT/f"{k}-{code}.npz"
            mark = path.with_suffix(".json")
            if not mark.exists():
                if net is None:
                    net = screen.network()
                values = screen.combine(extract(groups[k][i],net,i) for i in ids)
                screen.save_arrays(path,values)
                write(mark,dict(plan=digest,n=len(ids),sha=checksum(path)))
            require(parse(mark)==dict(plan=digest,n=len(ids),sha=checksum(path)),"Changed fitting block")
            n += len(ids)
        progress("features",part,n,digest)
        if not n%512:
            print("Training inputs",part,n,flush=True)
    write(OUT/f"extracted{part}.json",dict(plan=digest,n=n))


def train(digest):
    models = {}
    for k in MODES:
        files = {}
        for part in range(PARTS):
            require(parse(OUT/f"extracted{part}.json")==dict(plan=digest,n=2*SIZE//PARTS),"Missing shard")
            for code,ids in blocks(part,SIZE,64):
                path = OUT/f"{k}-{code}.npz"
                files[path.name] = checksum(path)
                require(parse(path.with_suffix(".json"))==dict(plan=digest,n=len(ids),sha=files[path.name]),
                        "Changed examples")
        data = screen.combine(screen.arrays(OUT/p) or None for p in files)
        for model in screen.MODELS:
            guard()
            name = k+"-"+model
            path = OUT/(name+".npz")
            mark = path.with_suffix(".json")
            y = data[model+"_y"]
            if not mark.exists():
                values = screen.fit(data[model],y,data["weight"] if model=="pixel" else None)
                screen.save_arrays(path,values)
                write(mark,dict(plan=digest,files=files,sha=checksum(path),n=len(y),pos=int(y.sum())))
            require(parse(mark)==dict(plan=digest,files=files,sha=checksum(path),n=len(y),pos=int(y.sum())),
                    "Changed classifier")
            models[name] = checksum(mark)
            print(name,len(y),int(y.sum()),flush=True)
    write(OUT/"frozen.json",dict(plan=digest,models=models))


def restore(digest):
    path = OUT/"frozen.json"
    record = parse(path)
    result = {k:[] for k in MODES}
    require(record["plan"]==digest,"Wrong training plan")
    for k in result:
        for m in screen.MODELS:
            name = k+"-"+m
            f = OUT/(name+".npz")
            mark = f.with_suffix(".json")
            require(record["models"][name]==checksum(mark) and parse(mark)["sha"]==checksum(f) and
                    parse(mark)["plan"]==digest,"Changed classifier")
            result[k].append(screen.Predictor(screen.arrays(f)))
    return result,checksum(path)


def evaluate(root,rows,part,digest):
    nets,binding = restore(digest)
    n, saved, model = 0,{},None
    for code,ids in blocks(part,len(rows),16):
        guard()
        f = OUT/f"val-{code}.json"
        if not f.exists():
            if model is None:
                model = screen.network()
            items = []
            for i in ids:
                images = rgb(root,rows[i])
                score = forward(model,images)
                results = {k:screen.filter_masks(score,images,*filters) for k,filters in nets.items()}
                y = target(root,rows[i])
                items.append(dict(i=i,key=key(rows[i]),modes={
                    k:{m:screen.count(p,y) for m,p in output.items()} for k,output in results.items()}))
            write(f,dict(inference=binding,items=items))
        verify(parse(f),ids,rows,binding)
        saved[f.name] = checksum(f)
        n += len(ids)
        progress("validation",part,n,digest)
    write(OUT/f"worker{part}.json",saved)


def verify(data,ids,rows,binding):
    require(data["inference"]==binding,"Changed evaluation model")
    for k in MODES:
        screen.verify(dict(inference=binding,records=[
            dict(i=x["i"],key=x["key"],counts=x["modes"][k]) for x in data["items"]]),ids,rows,binding)


def compare(a,b):
    x = np.stack((a[:,:3],b[:,:3]),axis=1)
    p,n = a[:,3:].T
    small = (p>0)&(p*100<=n)
    effects = dict(transition=transitions(x[small,0],x[small,1]))
    for k,v in (("all",x),("small",x[small]),("large",x[p*100>n])):
        effects[k] = [float(y[1]) for y in paired_iou(v[:,:,0],v.sum(2))]
    return effects


def publish(rows,digest):
    _,binding = restore(digest)
    q,raw,_ = records()
    data = {k:{m:np.full_like(raw,-1) for m in screen.ARMS} for k in MODES}
    saved = []
    for part in range(PARTS):
        hashes = {}
        for code,ids in blocks(part,len(rows),16):
            f = OUT/f"val-{code}.json"
            rec = parse(f)
            verify(rec,ids,rows,binding)
            hashes[f.name] = checksum(f)
            for k in data:
                for m in data[k]:
                    data[k][m][ids] = [v["modes"][k][m] for v in rec["items"]]
        worker = OUT/f"worker{part}.json"
        require(parse(worker)==hashes,"Invalid calibration evaluation")
        saved.append(checksum(worker))
    ref = score_change(q)
    def measure(v):
        a = score_change(v)
        a["passed"] = a["small_miss"]<875 and all(a[f]<=b for f,b in zip(LIMITS,BASELINE,strict=True))
        a["fp_no_increase"] = all(a[f]<=ref[f] for f in LIMITS)
        return a
    for k,v in data.items():
        require(np.array_equal(v["raw"],raw),"Raw model output differs from the CPU control")
        stack = np.stack((q,raw,v["joint"]),axis=1)
        for policy,pick in decisions(q,raw,v["joint"]).items():
            v[policy] = stack[np.arange(len(rows)),pick]
    scores = {k:{m:measure(a) for m,a in v.items()} for k,v in data.items()}
    contrasts = {}
    for m,a in data["fresh"].items():
        if m in ("raw","raw_agree"):
            continue
        contrasts[m] = dict(vs_seen=compare(data["seen"][m],a),vs_qwen=compare(q,a))
    audit = dict(plan=digest,inference=binding,shards=saved,n=len(rows),ref=REF,
                 base=ref,rows=scores,contrasts=contrasts)
    path = OUT/"scores.json"
    if path.exists():
        require(parse(path)==audit,"Calibration replay mismatch")
    else:
        write(path,audit)
    print("Verified",checksum(path))


def main(task):
    torch.set_num_threads(4)
    guard()
    require(task in ("prepare","smoke","fit","publish",*(s+str(i) for s in ("train","val")
            for i in range(PARTS))),"Unknown task")
    OUT.mkdir(exist_ok=True)
    with (OUT/(task+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        index = OUT/"pairs.json"
        if task=="prepare" and not index.exists():
            write(index,select())
        groups = parse(index)
        root, rows = validation("change",training("change"))
        check_split(groups,{r["group"] for r in rows})
        spec = plan()
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,spec)
        require(parse(path)==spec,"Changed calibration plan")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        if task=="prepare":
            return
        smoke = OUT/"smoke.json"
        if task=="smoke":
            net = screen.network()
            filters,_ = screen.restore(precision.PLAN)
            for k in MODES:
                examples = screen.combine(extract(item,net,i) for i,item in enumerate(groups[k][:24]))
                require(len(examples["region_y"]) and len(examples["pixel_y"]),"Empty fixture")
                for side in (512,1024):
                    r = next(x["row"] for x in groups[k] if x["row"]["size"]==[side,side])
                    ims = rgb(SOURCE,r)
                    pred = screen.filter_masks(forward(net,ims),ims,*filters)
                    ref,_ = precision.infer(net,filters,ims)
                    require(all(np.array_equal(pred[m],ref[m]) for m in screen.ARMS),"Inference mismatch")
            write(smoke,dict(plan=digest,train=48))
            print("Passed matched training fixture")
            return
        require(parse(smoke)==dict(plan=digest,train=48),"No verified training fixture")
        if task.startswith("train"):
            features(groups,int(task[-1]),digest)
        elif task=="fit":
            train(digest)
        elif task.startswith("val"):
            evaluate(root,rows,int(task[-1]),digest)
        else:
            publish(rows,digest)


if __name__=="__main__":
    main(sys.argv[1])
