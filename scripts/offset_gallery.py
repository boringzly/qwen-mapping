"""Private training examples, sampled by shift magnitude before visual inspection."""
import fcntl

import numpy as np

from qwen_rs.land_offsets import move_labels
from scripts.land_offsets import OUT,plan,summary,guard
from scripts.map_data import DATA,key,rgb,target,training,write
from scripts.night import checksum,parse,require
from scripts.sam_panel import url


def edges(y):
    z=np.zeros((*y.shape,4),np.uint8)
    for axis in (0,1):
        x=np.roll(y,1,axis=axis)
        boundary=(x!=y)&(x!=255)&(y!=255)
        if axis==0:
            boundary[0]=False
        else:
            boundary[:,0]=False
        z[boundary]=(255,228,67,255)
    return z


def gallery(rows,index):
    cells={k:[] for k in ("small","medium","large","rejected")}
    seen=set()
    for r in rows:
        k=key(r)
        x=index[k]
        if not x["eligible"] or r["group"] in seen:
            continue
        size=max(map(abs,x["offset"]))
        category=("small" if size<=4 else "medium" if size<=8 else "large") if x["accepted"] else "rejected"
        if len(cells[category])>=2:
            continue
        require(r["split"]=="train","Unexpected validation sample")
        y=target(DATA,r)
        item=dict(category=category,image=url(rgb(DATA,r)[0]),original=url(edges(y)),
                  candidate=url(edges(move_labels(y,x["offset"]))),**x)
        cells[category].append(item)
        seen.add(r["group"])
    require(len(seen)==8,"Missing offset examples")
    return [item for group in cells.values() for item in group]


def main():
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        checked=parse(OUT/"checked.json")
        rows=training("land")
        require(checked==dict(plan=checksum(OUT/"plan.json"),index=checksum(OUT/"private-index.json"),
                              audit=checksum(OUT/"audit.json")) and parse(OUT/"plan.json")==plan(),
                "Unchecked registration")
        index=parse(OUT/"private-index.json")
        require(parse(OUT/"audit.json")==dict(summary(rows,index),plan=checked["plan"]),"Changed statistics")
        path=OUT/"private-gallery.json"
        result=dict(audit=checked["audit"],items=gallery(rows,index))
        if not path.exists():
            write(path,result)
        require(parse(path)==result,"Changed examples")
        print("Training previews",checksum(path))


if __name__=="__main__":
    main()
