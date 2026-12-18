"""A second matched pass over new training regions using previously unused windows."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json

from scripts.extension_data import candidates, blocked, extract, index, slots
from scripts.night import checksum, atomic, parse, require
from scripts.weekend import ABC, POOL, audit

TARGET=POOL/"more"


def stage(target, old):
    require(not (target/"windows.json").exists(),"New windows already staged")
    (target/"sat").mkdir(parents=True,exist_ok=True)
    used={(t["scene"],t["x"],t["y"]) for t in old}
    split=index("satellite")
    work=defaultdict(list)
    for i,(pair,(name,x,y)) in enumerate(candidates("train",exclude=used)):
        require(split[name]["split"]=="train" and (name,x,y) not in used,"Reused crop")
        work[name].append((i,pair,x,y))
    jobs=[(k,split[k]["group"],"train",v) for k,v in sorted(work.items())]
    valid=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,tiles in enumerate(pool.map(partial(extract,target=target),jobs),1):
            valid.extend(tiles)
            if i%25==0:
                print(i,len(jobs),len(valid),flush=True)
    seen=blocked()
    for t in old:
        seen.update((t["sha"],t["reverse"]))
    vacancies=slots("train")
    picked={}
    for t in sorted(valid,key=lambda r:r["order"]):
        todo=vacancies[(*t["requests"],t["both"])]
        if todo and not seen.intersection((t["sha"],t["reverse"])):
            seen.update((t["sha"],t["reverse"]))
            for key in ("mask","image"):
                t[key]=target.name+"/"+t[key]
            picked[todo.pop()]=t
    require(len(picked)==2100 and not any(vacancies.values()),"Unfilled replacement slots")
    atomic(target/"windows.json",json.dumps(picked,sort_keys=True))
    print("complete",len(picked),len({t["scene"] for t in picked.values()}),flush=True)


def main():
    require(checksum(ABC/"sat.json")==audit()["sat"],"Old locations changed")
    old=[t for rows in parse(ABC/"sat.json").values() for t in rows.values()]
    stage(TARGET,old)


if __name__=="__main__":
    main()
