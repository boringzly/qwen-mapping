"""Paired, fixed-threshold re-scoring for the 4B expanded continuation series."""
import fcntl
import sys
from types import SimpleNamespace
import torch

from scripts import generation_job as job, evidence_audit as audit
from scripts.map_data import training,validation,write
from scripts.night import checksum,parse,require

ROOT=job.ROOT


def sealed(key):
    folder=job.location(key)
    stamp=folder/(key+".verified.json")
    return stamp.exists() and parse(stamp)==dict(sha=checksum(folder/(key+".audit.json")),plan=checksum(folder/"ready.json"))


def run(action,key):
    require(not torch.cuda.is_available() and action in ("score","check","preflight")
            and parse(ROOT/"ready.json")==job.plan(),"Wrong plan or device")
    parent=job.validate()
    validation("land",training("land"))
    _,records=validation("change",training("change"))
    groups,truth={v:{} for v in audit.audit.VIEWS},{}
    if action=="preflight":
        row,_=audit.read(job.prior,job.CONTROL,records,groups,truth)
        require(row==parent,"Expanded baseline changed")
        print("Verified parent",row["satellite"]["seven"],row["change"]["small_miss"],row["change"]["any_empty"])
        return
    arms=(job.CONTROL,key) if key in job.JOBS else next(
        (a,b) for a,b in job.CONTRASTS if key==a+"--"+b)
    data={}
    for name in arms:
        source=job.prior if name==job.CONTROL else job
        if name in job.OLD:
            source=SimpleNamespace(ROOT=job.GEN,verified=job.verified)
        row,values=audit.read(source,name,records,groups,truth)
        if name==job.CONTROL:
            require(row==parent,"Parent results changed")
        elif key not in job.JOBS:
            require(sealed(name) and row==parse(source.ROOT/(name+".audit.json"))["row"],"Unverified pair")
        data[name]=row,values
    left,right=arms
    old,a=data[left]
    new,b=data[right]
    change=audit.compare(old,new,a,b,groups,left,right)
    result=dict(job=right,control=left,weights={left:old["weights"],right:new["weights"]},
                plan=checksum(ROOT/"ready.json"),row=new,**change)
    if job.SERIES in ("raster","holiday") and key in job.JOBS:
        from scripts.raster_eval import verify
        result["maps"]=verify(key,new["weights"],new["change"])
    path=ROOT/(key+".audit.json")
    if action=="score" and not path.exists():
        write(path,result)
    require(parse(path)==result,"Different score on repeat")
    seal=dict(plan=result["plan"],sha=checksum(path))
    if action=="check":
        write(ROOT/(key+".verified.json"),seal)
    print(action,key,seal["sha"])


def contrasts():
    for a,b in job.CONTRASTS:
        k=a+"--"+b
        if sealed(a) and sealed(b) and not sealed(k):
            with (ROOT/(k+".lock")).open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not sealed(k):
                    run("score",k)
                    run("check",k)


if __name__=="__main__":
    torch.set_num_threads(2)
    if sys.argv[1:]==["contrasts"]:
        contrasts()
    else:
        run(*sys.argv[1:])
