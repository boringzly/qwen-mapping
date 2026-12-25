"""Prepare two budget-matched, training-only negative-query swaps. No GPU work is enqueued."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from PIL import Image

from qwen_rs.data import datasets
from scripts import scale, zoom
from scripts.map_data import DATA, DIGEST, TRAIN, ROOT, LABELS, key, write
from scripts.night import atomic, checksum, check_val, read, require
from scripts.sunday_data import link, VAL

OUT=ROOT/"grass-pairs"
GRASS,BARE=4,9
FIELDS=("foreground","category","query","instruction")
SEED=1225


def collect(rows):
    paired=defaultdict(list)
    for i,r in enumerate(rows):
        require(r["split"]=="train","Unexpected validation record")
        if r.get("dataset")=="land-cover-v2":
            require(r["task"]=="segment" and r["foreground"]==r["category"]
                    and r["query"]==LABELS[r["foreground"]],"Invalid land schema")
            paired[key(r)].append(i)
    require(len(paired)==9100,"Missing training tiles")
    info={}
    for k,ids in paired.items():
        classes={rows[i]["foreground"] for i in ids}
        require(len(ids)==len(classes)==2 and rows[ids[0]]["mask"]==rows[ids[1]]["mask"],"Invalid pair")
        with Image.open(DATA/rows[ids[0]]["mask"]) as im:
            counts=im.histogram()
        require(len(counts)==256 and not any(counts[11:255]) and sum(counts[:11])>0,"Invalid mask")
        for i in ids:
            info[i]=dict(tile=k,has={v for v,x in enumerate(counts[:11]) if x},classes=classes,
                         bare=2*counts[BARE]>=sum(counts[:11]))
    return info


def select(rows,info,limit):
    # Both arms use the same donor grass prompts. The displaced prompts must also
    # be identical, including their wording, and absent on both images.
    candidates=defaultdict(lambda:[[],[]])
    donors=[]
    rng=random.Random(SEED)
    for i,v in info.items():
        r=rows[i]
        c=r["foreground"]
        if c in v["has"] or GRASS in v["has"]:
            continue
        if c==GRASS and not v["bare"]:
            donors.append(i)
        if GRASS not in v["classes"]:
            candidates[(c,r["instruction"])][int(v["bare"])].append(i)
    rng.shuffle(donors)
    for pools in candidates.values():
        for pool in pools:
            rng.shuffle(pool)
    triples=[]
    used=set()
    exposure=Counter()
    for i in donors:
        src=info[i]
        if src["tile"] in used:
            continue
        choices=[]
        for (label,prompt),(other,bare) in candidates.items():
            if label in src["has"] or label in src["classes"]:
                continue
            while other and info[other[-1]]["tile"] in used:
                other.pop()
            bare[:]=[j for j in bare if info[j]["tile"] not in used]
            if other and bare:
                j=min(bare,key=lambda j:exposure[rows[j]["group"]])
                choices.append((exposure[rows[j]["group"]],rng.random(),other[-1],j))
        if not choices:
            continue
        _,_,a,b=min(choices)
        triples.append((i,a,b))
        used.update(info[t]["tile"] for t in (i,a,b))
        exposure[rows[b]["group"]]+=1
        if len(triples)>=limit:
            break
    return triples


def swap(rows,info,changes):
    result=rows.copy()
    for a,b in changes:
        for i,j in ((a,b),(b,a)):
            r,s=rows[i],rows[j]
            require(r["split"]==s["split"]=="train" and result[i] is r and info[i]["tile"]!=info[j]["tile"]
                    and r["foreground"] not in info[i]["has"]
                    and s["foreground"] not in info[i]["has"]|info[i]["classes"],"Unsafe negative swap")
            fields={f:s[f] for f in FIELDS}
            uid=hashlib.sha256((r["id"]+"\n"+s["instruction"]).encode()).hexdigest()
            result[i]=dict(r,**fields,id="grass-swap-"+uid)
    return result


def support(rows,info):
    prompts=Counter()
    negatives=Counter()
    groups=set()
    bare=0
    for i,v in info.items():
        r=rows[i]
        label=r["foreground"]
        positive=label in v["has"]
        prompts[label,r["instruction"],positive]+=1
        if not positive:
            negatives[label]+=1
            if label==GRASS and v["bare"]:
                bare+=1
                groups.add(r["group"])
    require(negatives==dict.fromkeys(range(1,11),325),"Changed negative counts")
    return prompts,dict(bare=bare,groups=len(groups))


def verify(root,swapped):
    check_val(root,zoom.VALID)
    ds,_,_=datasets(root,768,True)
    require(len(ds.items)==37000 and ds.pair_queries(42,4)==scale.PAIRS_TRAIN
            and len(ds)==scale.UNITS and ds.enable_land()==scale.LAND,"Unit drift")
    # The loader may reorder individual records internally. Match changed IDs, not offsets.
    remaining=set(swapped)
    for j,unit in enumerate(ds.units):
        names=[ds.items[i][0]["id"] for i in unit]
        if remaining.intersection(names):
            s=ds[j]
            for a,n in enumerate(names):
                if n in remaining:
                    y=s["paired_target" if a else "target"]
                    require((y>=0).any().item() and not (y>0).any().item(),"Swapped mask is not negative")
                    remaining.remove(n)
    require(not remaining,"Missing swapped samples")


def prepare():
    import fcntl
    import torch
    torch.set_num_threads(2)
    scale.validate()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/"ready.json").exists(),"Already prepared")
        rows=list(read(DATA/TRAIN))
        info=collect(rows)
        base,stats=support(rows,info)
        require(stats["bare"]==59,"Training support changed")
        # A fixed design cap of one third of all grass negatives. No validation-driven sampling.
        pairs=select(rows,info,325//3-stats["bare"])
        require(pairs and len({info[t]["tile"] for triple in pairs for t in triple})==3*len(pairs),
                "Missing or repeated swap tiles")
        print("Training-only matched swaps",len(pairs),flush=True)
        plan=dict(train=DIGEST,seed=SEED,original=stats,pairs=len(pairs),code=checksum(Path(__file__)))
        for tag,pos in (("control",1),("bare",2)):
            changes=[(p[0],p[pos]) for p in pairs]
            new=swap(rows,info,changes)
            prompts,summary=support(new,info)
            require(base==prompts and summary["bare"]==stats["bare"]+(len(pairs) if pos==2 else 0)
                    and len(set(r["id"] for r in new))==37000,"Unmatched supervision")
            ids={new[i]["id"] for pair in changes for i in pair}
            root=OUT/tag
            root.mkdir(exist_ok=True)
            for f in DATA.iterdir():
                if f.is_dir() or f.name==VAL:
                    link(root/f.name,f.absolute())
            body="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in new)
            if not (root/TRAIN).exists():
                atomic(root/TRAIN,body)
            require(checksum(root/TRAIN)==hashlib.sha256(body.encode()).hexdigest(),"Refusing a changed manifest")
            verify(root,ids)
            plan[tag]=dict(**summary,edited=len(ids),train=checksum(root/TRAIN))
            print(tag,plan[tag],flush=True)
        require(checksum(DATA/TRAIN)==DIGEST,"Original training cohort changed")
        write(OUT/"ready.json",plan)


if __name__=="__main__":
    prepare()
