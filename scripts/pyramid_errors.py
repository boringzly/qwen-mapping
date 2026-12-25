"""Read-only verification of grass false positives and road coverage on the fixed cohort."""
from collections import Counter
import json

import numpy as np
from scipy.ndimage import minimum_filter
import torch

from scripts import land_pyramid as study
from scripts.land_detail_audit import checked
from scripts.map_data import DATA, LABELS, key, target, training, validation
from scripts.night import checksum, parse, require
from scripts.pyramid_predict import AUDIT, PLAN


GRASS,ROAD,BARE = 4,6,9


def inspect(rows,root,read,name,reference):
    empty,road = Counter(),Counter()
    grass = []
    for r in rows:
        c = r["foreground"]
        y = target(root,r)
        pred = read(key(r))[name]==c
        actual = y==c
        if not actual.any():
            fp = pred & (y!=255)
            empty[c] += int(fp.sum())
            if c==GRASS:
                grass.append((int(fp.sum()),int((fp & (y==BARE)).sum()),r["group"]))
        if c==ROAD:
            strip = actual & ~minimum_filter(actual,5,mode="reflect")
            road.update(total=int(actual.sum()),found=int((pred & actual).sum()),
                        strip=int(strip.sum()),found_strip=int((pred & strip).sum()))
    audit = reference["rows"][name]["counts"]
    for c in range(1,11):
        require(empty[c]==audit[LABELS[c]]["empty_fp"],"Empty pixels differ")
    r = audit[LABELS[ROAD]]
    require(road["total"]==r["tp"]+r["fn"] and road["found"]==r["tp"] and len(grass)==20,
            "Incorrect road or grass cohort")
    top = sorted(grass,key=lambda t:-t[0])[:4]
    return dict(empty=sum(empty.values()),grass=empty[GRASS],bare_in_grass=sum(t[1] for t in grass),
                groups=len({t[2] for t in grass}),top_four=sum(t[0] for t in top),
                top_groups=len({t[2] for t in top}),road=dict(road))


def main():
    torch.set_num_threads(2)
    require(not torch.cuda.is_available() and checksum(study.OUT/"audit.json")==AUDIT and
            (LABELS[GRASS],LABELS[ROAD],LABELS[BARE])==("草地","道路","裸地"),"Wrong source")
    train = training("land")
    root,rows = validation("land",train)
    require(len(rows)==1000 and not {key(r) for r in train}.intersection(key(r) for r in rows),
            "Invalid split")
    report = parse(study.OUT/"audit.json")
    orig = study.fusion
    joint,_ = checked(orig,orig.Fusion,orig.STEPS,study.PARENT_PLAN)
    edge,_ = checked(study,lambda _:study.Pyramid(),study.STEPS,PLAN)
    for name,read in (("joint",joint),("edge",edge)):
        print(name,json.dumps(inspect(rows,root,read,name,report)),flush=True)
    for split,base,items in (("train",DATA,train),("validation",root,list({key(r):r for r in rows}.values()))):
        counts = np.array([np.bincount(target(base,r).ravel(),minlength=256)[:11] for r in items])
        print(split,"tiles",len(items),"groups",len({r["group"] for r in items}),
              "without grass",int((counts[:,GRASS]==0).sum()),"grass/road/bare %",
              (counts.sum(0)[[GRASS,ROAD,BARE]]/counts.sum()*100).round(3).tolist(),flush=True)


if __name__=="__main__":
    main()
