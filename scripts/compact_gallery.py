"""Private examples of confirmed changes in the large-area branch, drawn after inference."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import auto_compact_audit as study, compact_change_predict as runtime
from scripts.change_expert import count
from scripts.decision_gallery import errors
from scripts.map_data import ROOT, key, rgb, target, validation, training, write
from scripts.night import checksum, parse, require
from scripts.sam_panel import url

JOB = "p_all"
OUT = ROOT/"compact-gallery"


def group(rows):
    source = study.review.OUT/"audit.json"
    require(checksum(source)==study.SOURCE,"Wrong result")
    ref = parse(source)["rows"][JOB]
    original = study.original
    audit = original.temporal
    scores = audit.read_pairs(rows,{k:audit.SOURCE[k] for k in ("inference","validation")})
    j,m = scores["joint"],scores["match"]
    folder = original.trial.map_joint.ROOT/JOB
    base = parse(original.trial.OUT/(JOB+".json"))["rows"][JOB]
    require(checksum(folder/"change/review.jsonl")==base["records"] and
            checksum(folder/"final/rs.safetensors")==ref["weights"],"Wrong 4B source")
    cases = original.counts_by_id(folder)
    q = np.asarray([cases[r["id"]] for r in rows],np.int64)
    actions = study.review.choices(*[x[:,:2].sum(1) for x in (q,j,m)],q[:,4])
    for mode in ("fusion","compact"):
        pred = np.stack((q,j,m),1)[np.arange(len(rows)),actions[mode]]
        require(original.trial.change(pred)==ref["modes"][mode]["change"],"Different scores")
    # Only after freezing decisions do we stratify by truth and IoU for qualitative display.
    changed = actions["compact"]==2
    require((actions["fusion"][changed]==1).all(),"Wrong decision")
    p,n = q[:,3:].T
    large,small = p*100>n,(p>0)&(p*100<=n)
    good = lambda x: x[:,0]*2 >= x[:,:3].sum(1)
    gain,loss = ~good(j)&good(m),good(j)&~good(m)
    strata = {"large_gain":large&gain,"large_loss":large&loss,
              "small_gain":small&gain,"small_loss":small&loss}
    examples = {}
    for k,which in strata.items():
        idx = np.flatnonzero(which & changed)
        require(len(idx)>0,"Missing stratum")
        i = int(idx[0])
        examples[k] = (rows[i],np.stack((j[i],m[i])),len(idx))
    require(len({key(r) for r,_,_ in examples.values()})==4, "Repeated example")
    return examples,ref["weights"]


def inspect(root,row,gold,total,k,plan,action):
    frames = rgb(root,row)
    path = OUT/(k+".npy")
    if action=="run" and not path.exists():
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,np.stack(runtime.proposals(frames)),allow_pickle=False)
        tmp.replace(path)
    masks = np.load(path,allow_pickle=False)
    y = target(root,row)
    counts = np.array([count(m,y) for m in masks])
    require(np.array_equal(counts,gold) and masks[0].sum()>masks[1].sum(),"Different expert counts")
    record = dict(plan=plan,key=key(row),sha=checksum(path))
    seal = OUT/(k+".json")
    if action=="run" and not seal.exists():
        write(seal,record)
    require(record==parse(seal),"Changed mask")
    return dict(kind=k,prompt=row["instruction"],total=total,side=y.shape[0],images=list(map(url,frames)),
                truth=url(y*255),masks=list(map(url,masks)),errors=[errors(x,y) for x in masks],
                counts=counts.tolist())


def main(action):
    require(__debug__ and action in ("run","check") and not torch.cuda.is_available(),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/"stop").exists(),"Paused")
        study.review.guard()
        check = study.OUT/"checked.json"
        require(check.is_file() and parse(check)["sha"]==checksum(study.OUT/"audit.json") and
                parse(study.OUT/"audit.json")["plan"]==study.plan(),"Verify CLI first")
        root,rows = validation("change",training("change"))
        examples,weights = group(rows)
        config = dict(model=JOB,source=study.SOURCE,weights=weights,cli=checksum(study.OUT/"audit.json"),
                      version=checksum(Path(__file__)),examples=list(examples))
        cfg = OUT/"plan.json"
        if action=="run" and not cfg.exists():
            write(cfg,config)
        require(parse(cfg)==config,"Different plan")
        plan = checksum(cfg)
        items = [inspect(root,*args,k,plan,action) for k,args in examples.items()]
        gallery = dict(plan=plan,base=study.SOURCE,weights=weights,items=items)
        path = OUT/"private-gallery.json"
        if action=="run" and not path.exists():
            write(path,gallery)
        require(parse(path)==gallery,"Gallery drift")
        print(action,plan,checksum(path),[(r["kind"],r["total"],r["side"]) for r in items],flush=True)
        if action=="check":
            write(OUT/"checked.json",dict(plan=plan,sha=checksum(path)))


if __name__=="__main__":
    main(sys.argv[1])
