"""Private before/after evidence, deliberately sampled from four decision outcomes."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from qwen_rs.change_agreement import use_expert
from qwen_rs.change_review import review
from scripts import change_second, decision_review as study
from scripts.check_change_second import mask
from scripts.map_data import CD_SHA, ROOT, key, rgb, target, training, validation, write
from scripts.night import checksum, parse, require
from scripts.sam_panel import url


OUT = ROOT/"decision-gallery"
JOB = "q_all"
SOURCE = "8b8b4954f3e489b6debfb11ff84b43ca13221ea471594cef1094981b36334d21"
FILES = ("mask.png","mask-temporal.png","mask-review.png","result.json")


def cohort(rows):
    q,saved = study.model(JOB,rows)
    _,first,_ = study.prior.screen.records()
    other,_ = study.second("rgb_vae",rows)
    require(np.array_equal(q[:,3:],first[:,3:]) and np.array_equal(q[:,3:],other[:,3:]),"Different panel")
    a,b,c = (v[:,:2].sum(1) for v in (q,first,other))
    p,n = q[:,3:].T
    before = use_expert(a,b,n)["both"]
    keep = review(a,b,c,n)["both"]
    diff = before&~keep
    small = (p>0)&(p*100<=n)
    subsets = dict(clear=small&(b==0)&(q[:,0]>0),shrink=small&(b>0)&(first[:,0]==0)&(q[:,0]>0),
                   false_alarm=(p==0)&(b==0),lost=small&(first[:,0]>0)&(q[:,0]==0))
    # Skip the two selections already used for the CLI test, with no other ranking.
    grid = n==512**2
    for agree in (True,False):
        i = np.flatnonzero(before & grid & (keep==agree) & ((b>0)==agree))[0]
        grid[i] = False
    chosen = {}
    for (label,sel),expected in zip(subsets.items(),(58,35,202,20),strict=True):
        require((diff&sel).sum()==expected,"Different selection counts")
        i = int(np.flatnonzero(diff & sel & grid)[0])
        chosen[label] = (rows[i],np.stack((q[i],first[i],other[i])))
    require(len({key(r) for r,_ in chosen.values()})==4,"Repeated example")
    return chosen,saved["weights"]


def infer(root,label,row,plan):
    p = OUT/label
    if (p/"sealed.json").exists():
        return
    require(not p.exists(),"Unexpected incomplete selection")
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)/"sample"
        cmd = [sys.executable,"mapping.py","predict","--checkpoint",str(study.trial.map_joint.ROOT/JOB/"final"),
               "--prompt",row["instruction"],"--experts","auto-review","--images",
               *[str(root/f) for f in row["images"]],"--out",str(folder)]
        proc = subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        if proc.returncode:
            errors = proc.stderr.decode(errors="replace").strip().splitlines()
            raise RuntimeError("Failed "+label+": "+(errors[-1].split(":")[0] if errors else "unknown"))
        write(folder/"sealed.json",dict(plan=plan,tile=key(row),files={f:checksum(folder/f) for f in FILES}))
        folder.rename(p)
    print("Sealed",label,flush=True)


def errors(mask,y):
    colors = np.array([[0,0,0],[245,145,53],[48,151,240],[255,255,255]],np.uint8)
    return url(colors[mask.astype(np.uint8)+2*y])


def inspect(root,label,row,ref,plan):
    p = OUT/label
    require(parse(p/"sealed.json")==dict(plan=plan,tile=key(row),files={f:checksum(p/f) for f in FILES}),
            "Different gallery source")
    result = parse(p/"result.json")
    info = result["experts"]
    require(result["task"]=="change" and info["requested"]=="auto-review" and info["review"]=="disagree"
            and info["auto_selected"]==FILES[1] and info["selected"]==FILES[0]
            and info["reviewer_weights"]==change_second.WEIGHTS,"CPU decision differs from replay")
    q,f,s = preds = [mask(p/x) for x in FILES[:3]]
    y = target(root,row)
    counts = np.asarray([study.prior.study.count(pred,y) for pred in preds])
    require(np.array_equal(counts[1:],ref[1:]) and np.array_equal(counts[0,3:],ref[0,3:]) and
            (counts[0,0]>0)==(ref[0,0]>0),"Different CPU outcome")
    a,b,c = [int(v.sum()) for v in preds]
    require(bool(use_expert(a,b,y.size)["both"]) and not bool(review(a,b,c,y.size)["both"]),
            "Inconsistent mask selection")
    return dict(kind=label,prompt=row["instruction"],images=list(map(url,rgb(root,row))),truth=url(y*255),
                masks=list(map(url,preds)),errors=[errors(f,y),errors(q,y)],counts=counts.tolist(),
                identical_counts=bool(np.array_equal(counts[0],ref[0])))


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("run","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        study.guard(OUT)
        require(checksum(ROOT/"decision-rgb_vae"/"audit.json")==SOURCE,"Unexpected audit")
        root,rows = validation("change",training("change"))
        cases,weights = cohort(rows)
        files = ("scripts/decision_gallery.py","scripts/change_second.py","scripts/expert_predict.py",
                 "scripts/temporal_predict.py","mapping.py","qwen_rs/change_review.py")
        config = dict(model=JOB,weights=weights,reviewer=change_second.WEIGHTS,val=CD_SHA,base=SOURCE,
                      examples=list(cases),code={f:checksum(Path(f)) for f in files})
        path = OUT/"plan.json"
        if action=="run" and not path.exists():
            write(path,config)
        require(parse(path)==config,"Changed gallery")
        plan = checksum(path)
        if action=="run":
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(infer,root,k,r,plan) for k,(r,_) in cases.items()]
                for future in jobs:
                    future.result()
        items = [inspect(root,k,r,v,plan) for k,(r,v) in cases.items()]
        gallery = dict(plan=plan,base=SOURCE,weights=weights,items=items)
        path = OUT/"private-gallery.json"
        if action=="run" and not path.exists():
            write(path,gallery)
        require(parse(path)==gallery,"Gallery changed")
        print(action,plan,checksum(path),sum(i["identical_counts"] for i in items),flush=True)
        if action=="check":
            write(OUT/"checked.json",dict(plan=plan,sha=checksum(path)))


if __name__=="__main__":
    main(sys.argv[1])
