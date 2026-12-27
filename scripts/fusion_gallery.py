"""Private CPU replay examples from a fixed validation order, separate from reported scores."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from qwen_rs.temporal_selection import decisions
from scripts import auto_fusion_audit as study
from scripts.change_expert import count
from scripts.check_change_second import mask
from scripts.decision_gallery import errors
from scripts.map_data import CD_SHA, ROOT, key, rgb, target, training, validation, write
from scripts.night import checksum, parse, require
from scripts.sam_panel import url


OUT = ROOT/"fusion-gallery"
JOB = "q_land"
SOURCE = "1f62699e91646da3f402f8b2d9ecd73bb29a17083312250b82e79299cbf68eca"
FILES = ("mask.png","mask-fusion.png","fusion-difference.png","result.json")


def cohort(rows):
    require(checksum(study.OUT/"audit.json")==SOURCE and parse(study.OUT/"checked.json")["sha"]==SOURCE,
            "Verify the paired audit first")
    report = parse(study.OUT/"audit.json")
    require(report["plan"]==study.plan(),"Unexpected application")
    record = report["rows"][JOB]
    cases = study.counts_by_id(study.trial.map_joint.ROOT/JOB)
    q = np.asarray([cases[r["id"]] for r in rows],np.int64)
    temporal = study.temporal
    v = temporal.read_pairs(rows,{k:temporal.SOURCE[k] for k in ("inference","validation")})[study.expert.ARM]
    require(np.array_equal(q[:,3:],v[:,3:]), "Different cases")
    p,n = q[:,3:].T
    take = decisions(q[:,0]+q[:,1],v[:,0]+v[:,1],n)[study.expert.MODE]
    require(study.trial.change(np.where(take[:,None],v,q))==record["change"], "Unexpected replay")
    # Truth is used only to group already frozen outputs for display.
    small = (p>0)&(p*100<=n)
    large = p*100>n
    good = lambda x: x[:,0]*2 >= x[:,:3].sum(1)
    subsets = dict(large_gain=large&~good(q)&good(v), large_loss=large&good(q)&~good(v),
                   small_gain=small&(q[:,0]==0)&(v[:,0]>0), small_loss=small&(q[:,0]>0)&(v[:,0]==0))
    chosen = {}
    for name,subset in subsets.items():
        group = take&subset
        i = int(np.flatnonzero(group&(n==512**2))[0])
        chosen[name] = (rows[i],np.stack([q[i],v[i]]),int(group.sum()))
    require(len({key(r) for r,_,_ in chosen.values()})==4 and
            chosen["small_gain"][2]==49 and chosen["small_loss"][2]==103,"Changed outcome counts")
    return chosen,record["weights"]


def infer(root,label,row,plan):
    p = OUT/label
    if (p/"sealed.json").exists():
        return
    require(not p.exists(),"Unexpected incomplete selection")
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)/"sample"
        cmd = [sys.executable,"mapping.py","predict","--checkpoint",str(study.trial.map_joint.ROOT/JOB/"final"),
               "--prompt",row["instruction"],"--experts","auto-fusion","--images",
               *[str(root/f) for f in row["images"]],"--out",str(folder)]
        proc = subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        if proc.returncode:
            errors = proc.stderr.decode(errors="replace").strip().splitlines()
            raise RuntimeError("Failed "+label+": "+(errors[-1].split(":")[0] if errors else "unknown"))
        write(folder/"sealed.json",dict(plan=plan,tile=key(row),files={f:checksum(folder/f) for f in FILES}))
        folder.rename(p)
    print("Sealed",label,flush=True)


def inspect(root,label,row,ref,total,plan):
    p = OUT/label
    require(parse(p/"sealed.json")==dict(plan=plan,tile=key(row),files={f:checksum(p/f) for f in FILES}),
            "Changed gallery")
    record = parse(p/"result.json")
    info = record["experts"]
    require(record["task"]=="change" and info["requested"]=="auto-fusion"
            and info["specialist"]==study.expert.WEIGHTS and info["policy"]==study.expert.MODE,
            "Wrong inference branch")
    q,e = [mask(p/x) for x in FILES[:2]]
    y = target(root,row)
    counts = np.asarray([count(pred,y) for pred in (q,e)])
    require(np.array_equal(counts[1],ref[1]) and np.array_equal(counts[0,3:],ref[0,3:]),
            "Different expert or target")
    used = bool(decisions(q.sum(),e.sum(),q.size)[study.expert.MODE])
    require(info["selected"]==FILES[int(used)],"Different runtime decision")
    return dict(kind=label,prompt=row["instruction"],images=list(map(url,rgb(root,row))),truth=url(y*255),
                masks=list(map(url,(q,e))),errors=[errors(q,y),errors(e,y)],counts=counts.tolist(),
                reference=ref.tolist(),total=total,used=used)


def main(action):
    require(__debug__ and not torch.cuda.is_available() and action in ("run","check"),"CPU only")
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/"stop").exists(),"Paused")
        root,rows = validation("change",training("change"))
        cases,weights = cohort(rows)
        files = ("scripts/fusion_gallery.py","scripts/decision_gallery.py","scripts/auto_fusion_audit.py")
        config = dict(model=JOB,weights=weights,val=CD_SHA,base=SOURCE,examples=list(cases),
                      code={f:checksum(Path(f)) for f in files})
        path = OUT/"plan.json"
        if action=="run" and not path.exists():
            write(path,config)
        require(parse(path)==config,"Changed gallery")
        plan = checksum(path)
        if action=="run":
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(infer,root,k,r,plan) for k,(r,_,_) in cases.items()]
                for future in jobs:
                    future.result()
        items = [inspect(root,k,r,v,n,plan) for k,(r,v,n) in cases.items()]
        gallery = dict(plan=plan,base=SOURCE,weights=weights,items=items)
        path = OUT/"private-gallery.json"
        if action=="run" and not path.exists():
            write(path,gallery)
        require(parse(path)==gallery,"Gallery changed")
        print(action,plan,checksum(path),[(v["kind"],v["total"],v["used"],v["counts"]==v["reference"])
                                         for v in items],flush=True)
        if action=="check":
            write(OUT/"checked.json",dict(plan=plan,sha=checksum(path)))


if __name__=="__main__":
    main(sys.argv[1])
