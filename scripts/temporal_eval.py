"""Complete validation of the symmetric Qwen change decoders. Encode each pair once per run."""
from collections import Counter
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import atlas, temporal_train as study
from scripts.map_data import CD_SHA, DIGEST, key, rgb, target, training, validation, write
from scripts.map_specialist import score_change
from scripts.night import checksum, parse, read, require

OUT,ARMS = study.OUT,study.ARMS
PARTS,CHUNK = 6,8


def plan():
    require(parse(OUT/"plan.json")==study.protocol(),"Different training plan")
    return dict(train=DIGEST,val=CD_SHA,source=checksum(OUT/"plan.json"),parts=PARTS,chunk=CHUNK,
                n=22248,side="native",threshold=.5,code={p:checksum(Path(p)) for p in (
                    "scripts/temporal_eval.py","scripts/map_specialist.py","scripts/map_aligned.py",
                    "scripts/qwen_land_cache.py","pixels.py")})


def chunks(rows,part):
    require(part in range(PARTS),"Unknown validation shard")
    order = list(range(part,len(rows),PARTS))
    for j in range(0,len(order),CHUNK):
        yield OUT/f"part{part}-{j:05d}.json",order[j:j+CHUNK]


def verify(data,idx,rows,config):
    require(data["config"]==config and len(data["records"])==len(idx),"Inconsistent chunk")
    for i,v in zip(idx,data["records"],strict=True):
        row = rows[i]
        require(v["i"]==i and v["key"]==key(row) and set(v["counts"])==set(ARMS),"Wrong pair")
        for t,f,g,p,n in v["counts"].values():
            require(p==v["counts"][ARMS[0]][3] and p==t+g and n==int(np.prod(row["size"]))
                    and 0<=t<=p<=n and 0<=f<=n-p,"Invalid pixel counts")


@torch.inference_mode()
def predict(nets,encoders,frames):
    z = study.base.cache.encode(encoders[0],frames)
    q = study.vision.encode(encoders[1],frames)
    args = [torch.from_numpy(v)[None] for v in (np.stack(frames),z,q)]
    return {k:m[0].numpy() for k,m in study.predict(nets,*args).items()}


def worker(nets,root,rows,part,config):
    require(all(r["split"]=="val" for r in rows),"Evaluation split only")
    marker = OUT/f"worker{part}.json"
    if marker.is_file():
        return
    encoders = None
    records = {}
    n = 0
    for path,idx in chunks(rows,part):
        study.guard()
        if not path.exists():
            if encoders is None:
                encoders = (study.base.cache.aligned.encoder(),study.vision.visual.encoder())
            batch = []
            for i in idx:
                study.guard()
                row = rows[i]
                # The predictor sees only native RGB. No truth, sample ID, or size stratum.
                masks = predict(nets,encoders,rgb(root,row))
                y = target(root,row)
                batch.append(dict(i=i,key=key(row),counts={k:study.base.count(m,y) for k,m in masks.items()}))
            write(path,dict(config=config,records=batch))
        verify(parse(path),idx,rows,config)
        records[path.name] = checksum(path)
        n += len(idx)
        write(OUT/f"progress{part}.json",dict(**config,n=n,total=len(rows[part::PARTS])))
        if n==CHUNK or n%80==0:
            print("Checked",part,n,flush=True)
    write(marker,records)


def publish(rows,config):
    expected = {v["id"]:(v["positive"],v["pixels"]) for v in read(atlas.ROOT/"tiles/change/review.jsonl")}
    require(len(expected)==len(rows)==22248 and set(expected)=={r["id"] for r in rows},
            "Unmatched full validation")
    records = [None]*len(rows)
    shards = []
    for part in range(PARTS):
        hashes = {}
        for path,idx in chunks(rows,part):
            data = parse(path)
            verify(data,idx,rows,config)
            hashes[path.name] = checksum(path)
            for v in data["records"]:
                i = v["i"]
                require(records[i] is None and tuple(v["counts"][ARMS[0]][3:])==expected[rows[i]["id"]],
                        "Different ground truth or repeated pair")
                records[i] = v["counts"]
        marker = OUT/f"worker{part}.json"
        require(hashes==parse(marker),"Changed validation shard")
        shards.append(checksum(marker))
    require(all(records),"Partial validation")
    metrics = {k:score_change([v[k] for v in records]) for k in ARMS}
    result = dict(**config,n=len(rows),val=CD_SHA,train=DIGEST,rows=metrics,shards=shards)
    p = OUT/"scores.json"
    if p.exists():
        require(parse(p)==result,"Changed validation result")
    else:
        write(p,result)
    print("Verified",checksum(p),flush=True)


def main(task):
    torch.set_num_threads(8)
    study.guard()
    require(task in ("prepare","publish",*map(str,range(PARTS))),"Unexpected validation action")
    with (OUT/f"eval-{task}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec = plan()
        path = OUT/"validation.json"
        if task=="prepare" and not path.exists():
            write(path,spec)
        require(parse(path)==spec,"Validation plan drift")
        if task=="prepare":
            print("Evaluation plan",checksum(path))
            return
        train = training("change")
        root,rows = validation("change",train)
        require(len({key(r) for r in rows})==22248 and
                Counter(tuple(r["size"]) for r in rows)=={(512,512):12558,(1024,1024):9690}
                and not {key(r) for r in rows}.intersection(key(r) for r in train),"Invalid evaluation panel")
        nets,digest = study.frozen(train)
        config = dict(inference=digest,validation=checksum(path))
        if task=="publish":
            publish(rows,config)
        else:
            worker(nets,root,rows,int(task),config)


if __name__=="__main__":
    main(sys.argv[1])
