"""Same instruction slots, replay rows, sampler weights and paired-query budgets in all arms."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image

from scripts.extension_data import DATA, SOURCE, blocked, digest, index
from scripts.extension_split import CLASSES
from scripts.land_experiment import LAND, DIGESTS, VALID, TRAIN, VAL, PAIRS, UNITS
from scripts.land_manifest import link, PROMPTS, HELD
from scripts.night import atomic, require, read, parse, checksum

OLD = LAND/"diverse"


def air_pairs(records, train, seed=42):
    """Use whole native tiles. Balance positive queries while preserving absent-class negatives."""
    rng = random.Random(seed)
    seen, empty, sheets = Counter(), Counter(), Counter()
    choices = {}
    for k, r in sorted(records.items()):
        if r["split"] != ("train" if train else "val"):
            continue
        valid = [a for a in range(1, 8) if r["counts"][a] >= (512 if train else 1)]
        absent = [a for a in range(1, 8) if r["counts"][a] == 0]
        choices[k] = (valid, absent, r["sheet"])
    out = []
    if train:
        for both, n in ((True, 270), (False, 150)):
            pools = defaultdict(list)
            used = {k for k, *_ in out}
            for k, (pos, neg, _) in choices.items():
                if k in used:
                    continue
                pairs = combinations(pos, 2) if both else ((a,b) for a in pos for b in neg)
                for key in pairs:
                    pools[key].append(k)
            for _ in range(n):
                def priority(key):
                    a,b = key
                    return (seen[a]+(seen[b] if both else empty[b]), len(pools[key]), rng.random())
                eligible = [key for key in pools if pools[key]]
                require(eligible, "Insufficient aerial pairs")
                a,b = min(eligible, key=priority)
                k = min(pools[a,b], key=lambda v: (sheets[choices[v][2]], rng.random()))
                sheets[choices[k][2]] += 1
                seen[a] += 1
                (seen if both else empty)[b] += 1
                out.append((k, (a,b), both))
                for values in pools.values():
                    if k in values:
                        values.remove(k)
    else:
        order = sorted(choices)
        rng.shuffle(order)
        for k in order:
            pos, neg, _ = choices[k]
            rng.shuffle(pos)
            rng.shuffle(neg)
            n = 2 if len(pos)>1 and (not neg or rng.random()<.7) else min(len(pos), 1)
            chosen = sorted(pos,key=seen.__getitem__)[:n]
            seen.update(chosen)
            other = sorted(neg,key=empty.__getitem__)[:2-n]
            empty.update(other)
            require(len(chosen+other)==2, "Missing validation pair")
            out.append((k, tuple(chosen+other), n == 2))
    require(len(out) == len({k for k, *_ in out}) == (420 if train else 210), "Missing tiles")
    require(set(seen) == set(range(1,8)), "Class coverage changed")
    print("air", train, "positive", sorted(seen.items()), "absent", sorted(empty.items()), flush=True)
    return out


def aerial(avoid):
    records = index("aerial")
    output = []
    for train in (True, False):
        rows = []
        for i, (k, pair, both) in enumerate(air_pairs(records, train)):
            r = records[k]
            stem = "air/"+r["split"]+f"-{i:04d}"
            src = SOURCE/"航空"
            image, label = stem+".jpg", stem+".png"
            if not (DATA/image).exists():
                shutil.copyfile(src/"images_3b"/(k+".jpg"), DATA/image)
            if not (DATA/label).exists():
                shutil.copyfile(src/"labels"/(k+".png"), DATA/label)
            with Image.open(DATA/image) as im:
                sha, rev = digest(np.asarray(im)), digest(np.asarray(im)[..., ::-1])
            require(sha == r["rgb"] and checksum(DATA/label) == r["label"] and
                    sha not in avoid and rev not in avoid, "Invalid or repeated aerial image")
            avoid.update((sha,rev))
            rows.append(dict(image=image, mask=label, group="air-"+r["group"], requests=pair,
                             both=both, split=r["split"], sha=sha, label=r["label"]))
        output.append(rows)
    return output


def replace(pair, t, air=False):
    rows = []
    for j, (old, c) in enumerate(zip(pair, t["requests"])):
        key = Path(t["image"]).with_suffix("").as_posix().replace("/", "-")
        require(t["split"] == old["split"], "Wrong split")
        row = dict(old, id=f"{key}-{j}", source_id=key, group=t["group"], images=[t["image"]], mask=t["mask"])
        if air:
            name = CLASSES[c]
            text = old["instruction"].replace(old["query"], name)
            require(text in [s.format(name) for s in (*PROMPTS, HELD)], "Unexpected prompt")
            row.update(size=[1024,1024], foreground=c, category=c, query=name, instruction=text,
                       class_ids=list(range(8)))
            row.pop("ignore_index", None)
        else:
            require(c == old["foreground"], "Changed satellite query")
        rows.append(row)
    return rows


def build():
    from qwen_rs.data import datasets, spatial_weights
    require(not (DATA/"audit.json").exists(), "Already frozen")
    require(checksum(OLD/TRAIN) == DIGESTS["diverse"] and checksum(OLD/VAL) == VALID, "Reference changed")
    (DATA/"air").mkdir(exist_ok=True)
    sat = parse(DATA/"sat.json")
    avoid = blocked()
    for rows in sat.values():
        for t in rows.values():
            require(t["sha"] not in avoid and t["reverse"] not in avoid, "Repeated crop")
            avoid.update((t["sha"], t["reverse"]))
    air_train, air_val = aerial(avoid)
    source = list(read(OLD/TRAIN))
    valid = list(read(OLD/VAL))
    a = source[9000:]
    require(len(a)==5600 and all(r["dataset"]=="land-cover-v2" for r in a), "Wrong reference slots")
    b, c = a.copy(), a.copy()
    rng = random.Random(1218)
    replacement = {}
    for both, n in ((True,270),(False,150)):
        positions = [int(i) for i,t in sat["train"].items() if t["both"] == both]
        tiles = [t for t in air_train if t["both"] == both]
        require(len(positions)==n*5 and len(tiles)==n, "Wrong mix")
        rng.shuffle(tiles)
        replacement.update(zip(rng.sample(sorted(positions), n),tiles))
    for k,t in sat["train"].items():
        i=int(k)
        sl=slice(2*i,2*i+2)
        b[sl]=replace(a[sl],t)
        c[sl]=replace(a[sl],replacement[i],True) if i in replacement else b[sl]
    val_sat = [row for i in range(500) for row in replace(valid[i*2:i*2+2],sat["val"][str(i)])]
    val_air = [row for i,t in enumerate(air_val) for row in replace(valid[i*2:i*2+2],t,True)]
    info=dict(train={}, validation={}, images={}, sat=checksum(DATA/"sat.json"))
    seen = {}
    for name, rows in (("satellite",val_sat),("aerial",val_air)):
        root = DATA/name
        root.mkdir(exist_ok=True)
        link(root/("sat" if name=="satellite" else "air"), DATA/("sat" if name=="satellite" else "air"))
        atomic(root/VAL, "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
        info["validation"][name]=checksum(root/VAL)
        seen[name] = {r["group"] for r in rows}
    ref,_,_=datasets(OLD,768,True)
    weights = spatial_weights(ref.items)
    for name, focused, mix in (("B",b,(700,2100,0)),("C",c,(700,1680,420))):
        root=DATA/name
        root.mkdir(exist_ok=True)
        for entry in OLD.iterdir():
            if entry.is_dir() or entry.name==VAL:
                link(root/entry.name,entry)
        for domain in ("sat","air"):
            link(root/domain,DATA/domain)
        rows=source[:9000]+focused
        require(len(rows)==len({r["id"] for r in rows})==14600 and
                len({r["images"][0] for r in focused})==2800, "Duplicate instructions")
        require(not ({r["group"] for r in rows} & (seen["satellite"] | seen["aerial"])), "Validation leakage")
        totals=Counter(r["images"][0].split("/")[0] for r in focused[::2])
        require(tuple(totals[k] for k in ("areas","sat","air"))==mix, "Exposure drift")
        atomic(root/TRAIN, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
        train,_,_=datasets(root,768,True)
        require(weights==spatial_weights(train.items) and train.pair_queries(42,4)==PAIRS and len(train)==UNITS,
                "Different loss weighting or schedule")
        info["train"][name]=checksum(root/TRAIN)
        info["images"][name]=totals
    atomic(DATA/"aerial.json", json.dumps(dict(train=air_train,val=air_val)))
    info["air"]=checksum(DATA/"aerial.json")
    atomic(DATA/"audit.json",json.dumps(info,indent=2))
    print(info, flush=True)


if __name__=="__main__":
    build()
