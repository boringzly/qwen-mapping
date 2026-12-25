"""Match the two supervised maps to the ten previously selected local gallery examples."""
import numpy as np
from scripts.map_data import ROOT, SAT, VAL, key, target, paint, rgb, write, LABELS
from scripts.night import parse, require, checksum, read
from scripts.registered_score import map_index, maps_for
from scripts.sam_panel import url
from scripts import map_aligned, sam_prior


def errors(mask,gold,valid):
    # White overlap, orange false positive, blue false negative, dark grey void.
    image = np.zeros((*gold.shape,3),np.uint8)
    image[mask&gold] = (255,255,255)
    image[mask&~gold] = (255,134,43)
    image[~mask&gold] = (49,159,248)
    image[~valid] = (52,52,52)
    return url(image)


def main():
    old = ROOT/"flux"
    gallery = old/"gallery.json"
    require(parse(old/"pilot.json")["gallery"]==checksum(gallery),"Panel changed")
    index,_ = map_index()
    cases = parse(gallery)
    require(len(cases)==10 and checksum(SAT/VAL)==map_aligned.SAT_SHA,"Validation changed")
    rows = {(key(r),r["instruction"]):r for r in read(SAT/VAL)}
    items = []
    for j,c in enumerate(cases):
        i = 20*j
        info = parse(old/f"{i}.counts.json")
        label,tile = info["label"],info["tile"]
        r = rows[tile,c["prompt"]]
        code = maps_for(tile,index)
        src = dict(id=r["id"],size=r["size"],prompt=r["instruction"])
        z,route = sam_prior.load(i,src)
        y = target(SAT,r)
        valid = y!=255
        g = y==label
        require(label==r["foreground"]==j+1 and LABELS[label] in c["prompt"] and
                route=="segment" and c["image"]==url(rgb(SAT,r)[0]) and c["truth"]==url(g) and
                c["valid"]==url(valid) and c["label"]==url(paint(y)) and
                c["masks"]["base"]==url((z>=0)&valid),"Unmatched image or target")
        items.append(dict(prompt=c["prompt"],maps={k:url(paint(p)) for k,p in code.items()},
                     masks={k:url((p==label)&valid) for k,p in code.items()},
                     errors=errors(code["rgb_vae"]==label,g,valid)))
    path = ROOT/"private-aligned.json"
    write(path,dict(gallery=checksum(gallery),scores=checksum(map_aligned.OUT/"scores.json"),items=items))
    print("Aligned gallery",len(items),checksum(path))


if __name__=="__main__":
    main()
