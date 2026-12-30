"""Re-read native foreground counts for both current controls and each complete arm."""
import fcntl
import sys
import torch

from scripts import joint_job as job, evidence_audit as audit
from scripts.map_data import training,validation,write
from scripts.night import checksum,parse,require

ROOT=job.ROOT


def run(action,key):
    require(not torch.cuda.is_available() and action in ("score","check","preflight")
            and parse(ROOT/"ready.json")==job.plan(),"Wrong plan or device")
    job.validate()
    validation("land",training("land"))
    _,records=validation("change",training("change"))
    groups,truth={v:{} for v in audit.audit.VIEWS},{}
    if action=="preflight":
        k=job.base.CONTROL
        row,_=audit.read(job.base.old,k,records,groups,truth)
        require(row==parse(job.base.old.ROOT/(k+".audit.json"))["rows"][k],"Parent review drift")
        print("Reproduced",k,row["change"]["small_miss"])
        return
    control=job.reference()
    if key in job.JOBS:
        names=list(control)+[key]
    else:
        names=next([a,b] for a,b in job.CONTRASTS if key==a+"--"+b)
    data={}
    for name in names:
        src=job.base if name in control else job
        row,values=audit.read(src,name,records,groups,truth)
        if name in control:
            require(row==control[name],"Changed fourth epoch")
        elif key not in job.JOBS:
            require(sealed(name) and row==parse(ROOT/(name+".audit.json"))["row"],"Unverified arm")
        data[name]=(row,values)
    target=names[-1]
    row,values=data[target]
    deltas={}
    for ref in names[:-1]:
        prior,a=data[ref]
        deltas[ref]=audit.compare(prior,row,a,values,groups,ref,target)
    within=audit.audit.paired_masks({"original":groups["satellite"][target],
        "alt":groups["satellite_alt"][target]},audit.audit.FOCUS,names=("original","alt"),
        contrasts=[("original","alt")])["alt − original"]
    obj=dict(plan=checksum(ROOT/"ready.json"),job=target,row=row,within=within,
             comparisons=deltas,weights={k:v[0]["weights"] for k,v in data.items()})
    path=ROOT/(key+".audit.json")
    if action=="score" and not path.exists():
        write(path,obj)
    require(obj==parse(path),"Different independent replay")
    if action=="check":
        write(ROOT/(key+".verified.json"),dict(sha=checksum(path),plan=obj["plan"]))
    print(action,key,checksum(path))


def sealed(k):
    stamp=ROOT/(k+".verified.json")
    return stamp.exists() and parse(stamp)==dict(sha=checksum(ROOT/(k+".audit.json")),plan=checksum(ROOT/"ready.json"))


def contrasts():
    # Serialized only while selecting a completed pair. Both GPU controllers may call this.
    for a,b in job.CONTRASTS:
        key=a+"--"+b
        if not (sealed(a) and sealed(b)) or sealed(key):
            continue
        with (ROOT/(key+".lock")).open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if not sealed(key):
                run("score",key)
                run("check",key)


if __name__=="__main__":
    torch.set_num_threads(2)
    if sys.argv[1:]==["contrasts"]:
        contrasts()
    else:
        run(*sys.argv[1:])
