"""Audit the positive and negative pixel weights in the training-only change teacher."""
from collections import Counter, defaultdict
import fcntl
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.data import Instructions, read_target
from qwen_rs.map_supervision import MapSupervision, teacher_loss
from scripts import scale
from scripts.map_data import DATA, DIGEST, ROOT, key, training, write
from scripts.night import checksum, parse, require


OUT = ROOT/"change-teacher-support"
SOURCE = ROOT/"change"
EXPORT = "8eb9777476658434ee9474c80eec320853722bfd6d716eff6061828d1aa2b62d"
WEIGHTS = "2caf3028fc37e85407ed144be3504e104468ef3428262d10dd21971b2cc81f95"


def inputs():
    rows = training("change")
    ds = Instructions(DATA,"train",768,True)
    require(len(ds.items)==37000 and ds.pair_queries(42,4)==scale.PAIRS_TRAIN
            and len(ds)==scale.UNITS, "Different training plan")
    seen = set()
    for ids in ds.units:
        items = [ds.items[i] for i in ids]
        if not any(x[0]["dataset"]=="cd" for x in items):
            continue
        r,task,variant,_ = items[0]
        k = key(r)
        require(len(items)==1 and r["split"]=="train" and task=="change" and variant=="default"
                and k not in seen, "Unexpected training unit")
        seen.add(k)
    require(len(seen)==len(rows)==13200 and seen==set(map(key,rows)), "Incomplete training population")
    info = parse(SOURCE/"export.json")
    require(checksum(SOURCE/"export.json")==EXPORT and checksum(SOURCE/"expert.safetensors")==WEIGHTS
            and info==dict(train=DIGEST,n=13200,sha=checksum(SOURCE/"index.json"),teacher=WEIGHTS),
            "Changed teacher export")
    return rows


def setup():
    global teacher
    torch.set_num_threads(1)
    teacher = MapSupervision(ROOT,"change",DIGEST,.3)


def inspect(row):
    require(not (OUT/"stop").exists() and not (ROOT/"stop").exists() and row["split"]=="train"
            and row["dataset"]=="cd" and row["task"]=="change" and row["foreground"]==255,
            "Stopped or non-training input")
    y = read_target(DATA,row,"default",tuple(row["size"]))
    sample = dict(target=y)
    teacher.attach(sample,[row])
    value = sample["expert_prob"]
    require(y.shape==value.shape and value.dtype==torch.uint8 and (y>=0).all(),"Mismatched change targets")
    prob = value.numpy()
    gold = y.numpy()>0
    yes,no = gold & (prob>=141),~gold & (prob<=114)
    pos,neg,area,n = int(yes.sum()),int(no.sum()),int(gold.sum()),gold.size
    band = "empty" if area==0 else "tiny" if area*1000<=n else "mid" if area*100<=n else "large"
    # Verify the actual loss/sign and reduction on representative training units in each worker.
    check = (band,bool(pos),bool(neg))
    if check not in sampled:
        z = torch.zeros_like(y,requires_grad=True)
        loss = teacher_loss(dict(output=z),sample)
        grad, = torch.autograd.grad(loss,z)
        mask = torch.from_numpy(yes)/max(1,pos) + torch.from_numpy(no)/max(1,neg)
        expected = (.5-value.float()/255)*mask/max(1,int(pos>0)+int(neg>0))
        torch.testing.assert_close(grad,expected,atol=1e-12,rtol=1e-5)
        sampled.add(check)
    return band,dict(n=1,area=area,background=n-area,pos=pos,neg=neg,no_pos=int(pos==0),
                     no_neg=int(neg==0),both=int(pos>0 and neg>0),few=int(0<pos<=16),
                     pos_codes=int(prob[yes].sum()),neg_codes=int(prob[no].sum()))


sampled = set()


def summarize(items):
    counts = Counter()
    ratios = []
    for row in items:
        counts.update(row)
        if row["both"]:
            ratios.append(row["neg"]/row["pos"])
    require(counts["pos"]<=counts["area"] and counts["neg"]<=counts["background"]
            and len(ratios)==counts["both"], "Invalid teacher counts")
    return dict(counts,ratio_q10_q50_q90=np.percentile(ratios,[10,50,90]).tolist() if ratios else None)


def audit():
    rows = inputs()
    groups = defaultdict(list)
    with Pool(6,initializer=setup) as pool:
        for i,(band,r) in enumerate(pool.imap(inspect,rows,chunksize=16),1):
            groups[band].append(r)
            if i%3000==0 or i==len(rows):
                print("Checked",i,len(rows),flush=True)
    require(set(groups)=={"empty","tiny","mid","large"} and sum(map(len,groups.values()))==13200,
            "Wrong training strata")
    groups["small"] = groups["tiny"] + groups["mid"]
    code = {k:checksum(Path(k)) for k in ("scripts/change_teacher_support.py","qwen_rs/map_supervision.py",
                                         "qwen_rs/data.py","scripts/map_data.py")}
    return dict(train=DIGEST,export=EXPORT,teacher=WEIGHTS,n=len(rows),code=code,
                rows={k:summarize(v) for k,v in groups.items()})


def main(task):
    require(__debug__ and not torch.cuda.is_available() and task in ("run","check"),"Use the CPU image")
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with (OUT/"audit.lock").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = OUT/"audit.json"
        if task=="run":
            require(not path.exists(),"Existing support report")
            write(path,audit())
        else:
            require(parse(path)==audit(),"Different support replay")
            write(OUT/"checked.json",dict(audit=checksum(path),train=DIGEST))
        print(task,checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
