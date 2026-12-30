"""Paired reviews versus the common parent and, when both finish, the matched repeat."""
import sys
import fcntl
import torch

from scripts import geo_job as job, evidence_audit as audit
from scripts.map_data import training,validation,write
from scripts.night import checksum,parse,require


def run(action,name):
    root = job.ROOT
    require(not torch.cuda.is_available() and action in ("score","check","preflight") and
            parse(root/"ready.json")==job.plan(),"Verify the pinned CPU run")
    job.verify_parent()
    validation("land",training("land"))
    _,records = validation("change",training("change"))
    groups,truth = {v:{} for v in audit.audit.VIEWS},{}
    left,right = (tuple(job.JOBS) if name=="paired" else (job.CONTROL,name))
    def load(k):
        src = job if k in job.JOBS else job.old
        row,values = audit.read(src,k,records,groups,truth)
        if k==job.CONTROL:
            require(row==parse(job.old.ROOT/(k+".audit.json"))["rows"][k],"Baseline mismatch")
        return row,values
    old,a = load(left)
    if action=="preflight":
        print("Reproduced parent metrics",left,old["change"]["small_miss"])
        return
    new,b = load(right)
    result = dict(control=left,job=right,plan=checksum(root/"ready.json"),rows={left:old,right:new},
                  **audit.compare(old,new,a,b,groups,left,right))
    path = root/f"{name}.audit.json"
    if action=="score" and not path.exists():
        write(path,result)
    require(parse(path)==result,"Score not reproducible")
    print(action,name,checksum(path))
    if action=="check":
        write(root/f"{name}.verified.json",dict(plan=result["plan"],sha=checksum(path)))


if __name__=="__main__":
    torch.set_num_threads(2)
    action,name = sys.argv[1:]
    require(name in (*job.JOBS,"paired"),"Unknown comparison")
    with (job.ROOT/(name+".audit.lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(action,name)
