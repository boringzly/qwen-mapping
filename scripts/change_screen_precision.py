"""Continue the locked change filter evaluation with sign-preserving byte quantization.

Legacy chunks could only be saved if byte and logit decisions agreed on every pixel.
The immutable plan, filters, threshold, chunk boundaries and original scorer are retained.
"""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import change_screen as study
from scripts.map_data import training, validation, rgb, target, key, write
from scripts.night import require, checksum, parse


OUT = study.OUT
PLAN = "e94ddd1680a105495a3852305491b433c517e632c64f36f15212f3915b8a6fec"


def quantize(z):
    require(z.dtype==torch.float32 and torch.isfinite(z).all(),"Unexpected logit grid")
    p = z.sigmoid()
    score = (p*255).round().byte()
    # sigmoid can round very small negative logits up to exactly 0.5 in float32.
    # Resolve that tie using the pre-existing decision on the original logit.
    tie = (z<0)&(p==.5)
    if tie.any():
        require((z[tie].abs()<=1e-6).all() and (score[tie]==128).all(),"Non-numeric threshold mismatch")
        score[tie] = 127
    require(torch.equal(score>=128,z>=0),"Changed mask threshold")
    return score.numpy(),int(tie.sum())


@torch.inference_mode()
def infer(net,filters,images):
    pair = torch.from_numpy(np.stack(images))[None].permute(0,1,4,2,3)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        z = net(pair)[0,0]
    score,n = quantize(z)
    return study.filter_masks(score,images,*filters),n


def protocol():
    require(study.plan()==parse(OUT/"plan.json") and checksum(OUT/"plan.json")==PLAN,
            "Different experiment")
    require(parse(OUT/"smoke.json")==dict(plan=PLAN,n=32),"Unverified training fixture")
    return dict(plan=PLAN,inference=checksum(OUT/"inference.json"),
                implementation=checksum(Path(__file__)),rule="negative logit at float32 sigmoid tie maps to 127")


def evaluate(rows,root,part,nets,digest,patch):
    require(len(rows)==22248 and all(r["split"]=="val" for r in rows),"Expected fixed validation")
    done = OUT/f"worker{part}.json"
    if done.exists():
        return
    net = None
    hashes = {}
    progress = OUT/f"progress{part}.json"
    prior = parse(progress) if progress.exists() else dict(n=0,inference=digest)
    require(prior["inference"]==digest,"Changed worker state")
    n = 0
    for path,ids in study.chunks(rows,part):
        study.guard()
        if not path.exists():
            if net is None:
                net = study.network()
            records = []
            for i in ids:
                study.guard()
                r = rows[i]
                pred,ties = infer(net,nets,rgb(root,r))
                y = target(root,r)
                records.append(dict(i=i,key=key(r),ties=ties,counts={k:study.count(p,y) for k,p in pred.items()}))
            write(path,dict(inference=digest,records=records,precision=patch))
            if n<=prior["n"]:
                print("Resumed",part,n,"ties",sum(r["ties"] for r in records),flush=True)
        data = parse(path)
        study.verify(data,ids,rows,digest)
        check_precision(data,patch)
        hashes[path.name] = checksum(path)
        n += len(ids)
        if n>prior["n"]:
            write(progress,dict(inference=digest,n=n))
            if n%320==0:
                print("Validated",part,n,flush=True)
    write(done,hashes)


def check_precision(data,patch):
    if "precision" not in data:
        require(all("ties" not in r for r in data["records"]),"Untagged adjustment")
        return 0,0
    require(data["precision"]==patch and all(type(r.get("ties")) is int and
            0<=r["ties"]<=r["counts"]["raw"][4] for r in data["records"]),"Wrong precision protocol")
    return len(data["records"]),sum(r["ties"] for r in data["records"])


def main(task):
    torch.set_num_threads(4)
    require(task in ("prepare","publish",*map(str,range(study.PARTS))),"Only frozen evaluation allowed")
    study.guard()
    # Coordinate even with old workers. A finished shard is never re-run.
    lockname = task if task!="prepare" else "prepare-precision"
    with (OUT/(lockname+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if task.isdigit() and (OUT/f"worker{task}.json").exists():
            return
        cfg = protocol()
        spec = OUT/"precision.json"
        if task=="prepare" and not spec.exists():
            write(spec,cfg)
        require(parse(spec)==cfg,"Changed precision patch")
        patch = checksum(spec)
        print("Precision",patch,flush=True)
        if task=="prepare":
            return
        train = training("change")
        root,rows = validation("change",train)
        require(not set(map(key,train)).intersection(map(key,rows)),"Overlapping data")
        nets,binding = study.restore(PLAN)
        require(binding==cfg["inference"],"Changed frozen models")
        if task!="publish":
            evaluate(rows,root,int(task),nets,binding,patch)
            return
        data = study.audit(rows,PLAN,binding)
        processed = ties = 0
        for part in range(study.PARTS):
            for path,_ in study.chunks(rows,part):
                n,t = check_precision(parse(path),patch)
                processed += n
                ties += t
        report = OUT/"precision-report.json"
        result = dict(precision=patch,inference=binding,prior=len(rows)-processed,new=processed,
                      ties=ties,shards=data["shards"])
        for dest,value in ((report,result),(OUT/"scores.json",data)):
            if dest.exists():
                require(parse(dest)==value,"Result mismatch")
            else:
                write(dest,value)
        print("Verified",checksum(OUT/"scores.json"),checksum(report),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
