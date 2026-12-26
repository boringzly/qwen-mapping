"""Reweight existing training pixel examples by connected component size.

Keep training class mass, sampling, specialist, proposals and thresholds fixed.
The input log-area is the first region feature in qwen_rs.change_filter.
"""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.change_union import choices
from scripts import change_calibration as cal, change_union_audit as votes
from scripts.map_data import ROOT, CD_SHA, training, validation, rgb, target, key, write
from scripts.night import checksum, parse, require
from scripts.transfer_audit import change, paired_change


OUT = ROOT/"cd-component"
COEFFICIENTS = {"sqrt":.5,"equal":1.}
CONTROL = "77a539a1c3f92c6641aaa771e1b4d123d1f09bbb87432333e3b287b8f692d5ad"
CALIBRATION = "b4e904aa99ac964835dd4a6c5d5bc2aacd3d070b7ef39556f7d1c686d2cef931"
ARMS = ("pixel","joint","union","rescue","union_agree","union_trim")


def guard():
    cal.guard()
    require(not (OUT/"stop").exists(), "Paused")


def plan():
    votes.plan()
    require(checksum(cal.OUT/"scores.json")==CALIBRATION and checksum(votes.OUT/"scores.json")==CONTROL,
            "Reference changed")
    return dict(source=cal.FULL,split=checksum(cal.OUT/"pairs.json"),group="fresh",train_n=cal.SIZE,
                calibration=CALIBRATION,control=CONTROL,frozen=votes.FROZEN,expert=cal.screen.WEIGHT,
                coefficients=COEFFICIENTS,preserve="training mass per class",fit=cal.screen.ARGS,
                arms=list(ARMS),val=CD_SHA,n=22248,parts=cal.PARTS,threshold=.5,
                code={p:checksum(Path(p)) for p in ("scripts/change_component.py",
                    "scripts/change_union_audit.py","qwen_rs/change_filter.py","scripts/change_screen.py")})


def pixel_weights(log_area, labels, original, exponent):
    w = np.asarray(original,dtype=np.float64)
    y = np.asarray(labels)
    a = np.asarray(log_area,dtype=np.float64)
    if (a.ndim!=1 or a.shape!=y.shape or a.shape!=w.shape or set(np.unique(y))!={0,1}
            or not np.isfinite(w).all() or not (w>0).all() or exponent not in (0,.5,1.)
            or not np.all((a>0)&(a<15))):
        raise ValueError("Invalid training examples")
    area = np.rint(np.expm1(a))
    if np.any((area<1)|(area>1024**2)) or not np.allclose(np.log1p(area),a,atol=1e-6,rtol=0):
        raise ValueError("Invalid log-area feature")
    adjusted = w/area**exponent
    for cls in (0,1):
        i = y==cls
        adjusted[i] *= w[i].sum()/adjusted[i].sum()
        require(np.isclose(w[i].sum(),adjusted[i].sum(),rtol=1e-10),"Changed training prior")
    return adjusted


def inputs():
    mark = parse(cal.OUT/"fresh-pixel.json")
    record = parse(cal.OUT/"frozen.json")
    require(record["models"]["fresh-pixel"]==checksum(cal.OUT/"fresh-pixel.json") and
            mark["plan"]==votes.PLAN,"Changed training index")
    parts = []
    for i in range(cal.PARTS):
        for code,ids in cal.blocks(i,cal.SIZE,64):
            path = cal.OUT/f"fresh-{code}.npz"
            digest = checksum(path)
            require(digest==mark["files"][path.name] and
                    parse(path.with_suffix(".json"))==dict(plan=votes.PLAN,n=len(ids),sha=digest),
                    "Training block changed")
            parts.append(cal.screen.arrays(path))
    d = cal.screen.combine(parts)
    x,y,w = d["pixel"],d["pixel_y"],d["weight"]
    require(len(parts)==len(mark["files"]) and len(y)==mark["n"]==1138067 and
            int(y.sum())==mark["pos"]==316173, "Training sample mismatch")
    return x,y,w


def fit(digest):
    x,y,w = inputs()
    small = x[:,0]<np.log1p(256)
    def summary(weights):
        return dict(mass=float(weights.sum()),positive=float(weights[y==1].sum()),
                    small_positive=float(weights[small&(y==1)].sum()))
    models = {}
    for name,exponent in COEFFICIENTS.items():
        guard()
        path = OUT/(name+".npz")
        mark = path.with_suffix(".json")
        weights = pixel_weights(x[:,0],y,w,exponent)
        if not mark.exists():
            cal.screen.save_arrays(path,cal.screen.fit(x,y,weights))
            write(mark,dict(plan=digest,sha=checksum(path),stats=summary(weights)))
        require(parse(mark)==dict(plan=digest,sha=checksum(path),stats=summary(weights)),"Changed fit")
        models[name] = checksum(mark)
        print("Trained",name,summary(weights),flush=True)
    result = dict(plan=digest,models=models,baseline=summary(w.astype(np.float64)))
    path = OUT/"frozen.json"
    if not path.exists():
        write(path,result)
    require(parse(path)==result, "Frozen parameters differ")


def restore(digest):
    path = OUT/"frozen.json"
    frozen = parse(path)
    require(frozen["plan"]==digest and set(frozen["models"])==set(COEFFICIENTS),"Incomplete fit")
    original,_ = cal.restore(votes.PLAN)
    region = original["fresh"][0]
    nets = {}
    for name in COEFFICIENTS:
        f = OUT/(name+".npz")
        mark = f.with_suffix(".json")
        require(frozen["models"][name]==checksum(mark) and parse(mark)["sha"]==checksum(f)
                and parse(mark)["plan"]==digest, "Changed pixel classifier")
        nets[name] = (region,cal.screen.Predictor(cal.screen.arrays(f)))
    return nets,checksum(path)


def predictions(net,filters,images):
    score = cal.forward(net,images)
    return {k:cal.screen.filter_masks(score,images,*pair) for k,pair in filters.items()}


def verify(block,ids,rows,binding,code,worker):
    old = cal.OUT/f"val-{code}.json"
    require(checksum(old)==worker[old.name], "Changed control block")
    reference = parse(old)
    cal.verify(reference,ids,rows,votes.FROZEN)
    require(block["inference"]==binding and len(block["items"])==len(ids), "Wrong evaluation input")
    for name in COEFFICIENTS:
        records = [dict(i=v["i"],key=v["key"],counts=v["modes"][name]) for v in block["items"]]
        cal.screen.verify(dict(inference=binding,records=records),ids,rows,binding)
        for a,b in zip(records,reference["items"],strict=True):
            for m in ("raw","region"):
                require(a["counts"][m]==b["modes"]["fresh"][m],"Frozen foreground changed")


def control(part):
    path = cal.OUT/f"worker{part}.json"
    require(checksum(path)==parse(cal.OUT/"scores.json")["shards"][part],"Changed control shard")
    return parse(path)


def evaluate(root,rows,part,digest):
    worker = control(part)
    filters,binding = restore(digest)
    n, net, hashes = 0,None,{}
    for code,ids in cal.blocks(part,len(rows),16):
        guard()
        path = OUT/f"val-{code}.json"
        if not path.exists():
            if net is None:
                net = cal.screen.network()
            items = []
            for i in ids:
                masks = predictions(net,filters,rgb(root,rows[i]))
                y = target(root,rows[i])
                items.append(dict(i=i,key=key(rows[i]),modes={k:{m:cal.screen.count(x,y) for m,x in v.items()}
                                                              for k,v in masks.items()}))
            write(path,dict(inference=binding,items=items))
        verify(parse(path),ids,rows,binding,code,worker)
        hashes[path.name] = checksum(path)
        n += len(ids)
        write(OUT/f"progress{part}.json",dict(plan=digest,n=n))
        if n%512==0:
            print("Validated",part,n,flush=True)
    write(OUT/f"worker{part}.json",hashes)


def publish(rows,digest):
    _,binding = restore(digest)
    q,raw,_ = cal.records()
    baseline = votes.evidence(rows,q,raw,parse(cal.OUT/"scores.json"))["fresh"]
    data = {k:{m:np.full_like(q,-1) for m in cal.screen.ARMS} for k in COEFFICIENTS}
    shards = []
    for part in range(cal.PARTS):
        worker = control(part)
        hashes = {}
        for code,ids in cal.blocks(part,len(rows),16):
            path = OUT/f"val-{code}.json"
            block = parse(path)
            verify(block,ids,rows,binding,code,worker)
            hashes[path.name] = checksum(path)
            for k,v in data.items():
                for m in v:
                    v[m][ids] = [x["modes"][k][m] for x in block["items"]]
        path = OUT/f"worker{part}.json"
        require(parse(path)==hashes,"Different counts")
        shards.append(checksum(path))
    ref = parse(votes.OUT/"scores.json")["rows"]["fresh"]
    for m in ARMS:
        require(all(ref[m][k]==x for k,x in change(baseline[m]).items()), "Baseline not reproduced")
    results = {}
    for k,v in data.items():
        require(np.array_equal(v["raw"],raw) and np.array_equal(v["region"],baseline["region"]),
                "Changed expert")
        u = v["union"] = votes.union_counts(raw,v["region"],v["pixel"],v["joint"])
        for m,take in choices(q[:,:2].sum(1),u[:,:2].sum(1),q[:,4]).items():
            v[m] = np.where(take[:,None],u,q)
        pick = cal.decisions(q,raw,v["joint"])["rescue"]
        v["rescue"] = np.stack((q,raw,v["joint"]),axis=1)[np.arange(len(q)),pick]
        results[k] = {m:dict(change=change(v[m]),vs_control=paired_change(baseline[m],v[m]),
                             vs_qwen=paired_change(q,v[m])) for m in ARMS}
    report = dict(plan=digest,control=CONTROL,shards=shards,n=len(rows),val=CD_SHA,
                  binding=binding,training=parse(OUT/"frozen.json"),rows=results)
    path = OUT/"scores.json"
    if not path.exists():
        write(path,report)
    require(parse(path)==report,"Component replay differs")
    print("Verified",checksum(path),flush=True)


def main(task):
    torch.set_num_threads(4)
    require(task in ("prepare","fit","publish","val0","val1","val2"),"Unknown stage")
    OUT.mkdir(exist_ok=True)
    guard()
    with (OUT/(task+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec = plan()
        root,rows = validation("change",training("change"))
        groups = parse(cal.OUT/"pairs.json")
        cal.check_split(groups,{r["group"] for r in rows})
        path = OUT/"plan.json"
        if task=="prepare" and not path.exists():
            write(path,spec)
        require(parse(path)==spec,"Different experiment")
        digest = checksum(path)
        print("Plan",digest,flush=True)
        smoke = OUT/"smoke.json"
        if task=="prepare":
            if smoke.exists():
                require(parse(smoke)==dict(plan=digest,n=8),"Different training smoke test")
                return
            x,y,w = inputs()
            examples = x[:20000]
            old,_ = cal.restore(votes.PLAN)
            nets = {k:(old["fresh"][0],cal.screen.Predictor(cal.screen.fit(examples,y[:20000],
                    pixel_weights(examples[:,0],y[:20000],w[:20000],v)))) for k,v in COEFFICIENTS.items()}
            net = cal.screen.network()
            for item in groups["fresh"][:8]:
                images = rgb(cal.SOURCE,item["row"])
                values = predictions(net,nets,images)
                control_masks = predictions(net,dict(control=old["fresh"]),images)["control"]
                for masks in values.values():
                    require(all(np.array_equal(masks[m],control_masks[m]) for m in ("raw","region"))
                            and np.array_equal(masks["joint"],masks["region"]&masks["pixel"]),"Bad fixture")
            write(smoke,dict(plan=digest,n=8))
            print("Verified training fixture",flush=True)
            return
        require(parse(smoke)==dict(plan=digest,n=8),"Missing fixture")
        if task=="fit":
            fit(digest)
        elif task.startswith("val"):
            evaluate(root,rows,int(task[-1]),digest)
        else:
            publish(rows,digest)


if __name__=="__main__":
    main(sys.argv[1])
