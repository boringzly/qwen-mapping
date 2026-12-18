"""Independent CPU audit before publishing comparisons."""
from collections import Counter
import json

import numpy as np
from PIL import Image

from scripts.extension_experiment import ROOT, DATA, audit, dataset, plan, TRAIN
from scripts.extension_data import blocked, digest, index
from scripts.land_experiment import VAL
from scripts.night import atomic, check_val, checksum, parse, read, require


def inspect():
    info = audit()
    hashes = blocked()
    assets, cover = {}, {}
    for short, domain in (("sat", "satellite"), ("air", "aerial")):
        file = DATA/(short+".json" if short=="sat" else "aerial.json")
        require(checksum(file)==info[short], "Tile index changed")
        split = index(domain)
        by_hash = {v["rgb"]:v for v in split.values()} if short=="air" else {}
        populations = {}
        for part, values in parse(file).items():
            rows = list(values.values()) if short=="sat" else values
            groups, sources = set(), set()
            for r in rows:
                if short=="sat":
                    origin = split[r["scene"]]
                    require(origin["split"]==part and "sat-"+origin["group"]==r["group"], "Wrong scene")
                    sources.add(r["scene"])
                else:
                    origin=by_hash[r["sha"]]
                    require(origin["split"]==part and "air-"+origin["group"]==r["group"], "Wrong sheet")
                    sources.add(origin["sheet"])
                with Image.open(DATA/r["image"]) as rgb, Image.open(DATA/r["mask"]) as label:
                    require(rgb.size==label.size and rgb.mode=="RGB" and label.mode=="L", "Bad raster pair")
                    sha, rev = digest(np.asarray(rgb)), digest(np.asarray(rgb)[..., ::-1])
                    mask = np.asarray(label)
                    label_sha = digest(mask) if short=="sat" else checksum(DATA/r["mask"])
                    require(sha==r["sha"] and label_sha==r["label"] and
                            sha not in hashes and rev not in hashes, "Duplicate or changed source")
                    hashes.update((sha,rev))
                    counts = np.bincount(mask.ravel(), minlength=256)
                    require(counts[255] <= mask.size//10 and not counts[(11 if short=="sat" else 8):255].any(),
                            "Invalid mask codes")
                    support = [counts[c] for c in r["requests"]]
                    if part=="train" or short=="sat":
                        require(support[0]>=512 and (support[1]>=512 if r["both"] else support[1]==0),
                                "Query support changed")
                    assets[r["image"]] = r
                    groups.add(r["group"])
            populations[part]=groups
            cover[domain+"-"+part]=dict(images=len(rows), groups=len(groups), sources=len(sources))
        require(not populations["train"].intersection(populations["val"]), "Geographical overlap")
        check_val(DATA/domain,info["validation"][domain])
    rows = {}
    for name in "ABC":
        plan(name)
        root=dataset(name)
        rows[name]=list(read(root/TRAIN))
        for row in rows[name]:
            for k in row["images"]+([row["mask"]] if "mask" in row else []):
                require((root/k).is_file(), "Missing input")
        require(rows[name][:9000]==rows["A"][:9000], "Unmatched historical replay")
    require(sum(a!=b for a,b in zip(rows["A"],rows["B"]))==4200 and
            sum(b!=c for b,c in zip(rows["B"],rows["C"]))==840, "Unmatched slots")
    require(all(a["instruction"]==b["instruction"] for a,b in zip(rows["A"][9000:],rows["B"][9000:])),
            "Satellite wording changed")
    for name, items in (("B",rows["B"][9000:]), ("C",rows["C"][9000:]),
                        *((k,list(read(DATA/k/VAL))) for k in ("satellite","aerial"))):
        for i in range(0,len(items),2):
            a,b=items[i:i+2]
            p=a["images"][0]
            require(a["images"]==b["images"] and a["mask"]==b["mask"] and
                    a["foreground"]!=b["foreground"],"Broken pair")
            if p.startswith("areas/"):
                continue
            tile=assets[p]
            require(tile["mask"]==a["mask"] and tile["split"]==a["split"]==b["split"] and
                    tile["requests"]==[a["foreground"],b["foreground"]], "Wrong label or split")
    print(cover,flush=True)
    atomic(ROOT/"coverage.json",json.dumps(cover))


if __name__=="__main__":
    inspect()
