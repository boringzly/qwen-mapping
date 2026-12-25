"""Frozen test of FLUX region boundaries only, rejecting all generated category names."""
from collections import Counter

import numpy as np
from scipy import ndimage as ndi
import torch

from qwen_rs.diagnostics import edge_counts, scores
from scripts import map_aligned
from scripts.map_copy_audit import decode
from scripts.map_data import ROOT, SAT_SHA, key, paint, rgb, target, training, validation, write
from scripts.map_flux import colors
from scripts.map_geometry import GALLERY
from scripts.night import checksum, parse, require
from scripts.registered_score import map_index, maps_for
from scripts.sam_panel import url

TRIAL = "395d992309273d608efd9f64b5751adba543ce40f6d6d4bb11f13d231fd128dc"
MODES = ("base","smooth","rotated","plain","example")


def refine(code,region):
    """Unique plurality in a 9x9 window, restricted to the center's region ID. Ignore exterior."""
    require(code.shape==region.shape and code.ndim==2 and code.dtype==region.dtype==np.uint8
            and code.max()<=10, "Invalid grid")
    best = np.zeros_like(code)
    result = code.copy()
    tie = np.zeros_like(code,dtype=bool)
    for group in np.unique(region):
        mask = region==group
        for label in np.unique(code[mask]):
            vote = ndi.uniform_filter((mask & (code==label)).astype(np.float32),9,mode="constant")
            counts = np.rint(vote*81).astype(np.uint8)
            more = mask & (counts>best)
            tie[mask & (counts==best)] = True
            tie[more] = False
            result[more] = label
            best[more] = counts[more]
    result[tie] = code[tie]
    require((best>0).all(),"Missing local predictions")
    return result


def evaluate(maps,y):
    valid = y!=255
    rows = {}
    old = (maps["base"]!=y)&valid
    for k,m in maps.items():
        wrong = (m!=y)&valid
        c = Counter(valid=int(valid.sum()),wrong=int(wrong.sum()),fixed=int((old&~wrong).sum()),
                    hurt=int((wrong&~old).sum()),changed=int(((m!=maps["base"])&valid).sum()))
        for label in range(1,11):
            c.update(edge_counts(torch.from_numpy(m==label),torch.from_numpy(y==label),
                                 torch.from_numpy(valid)))
        require(c["wrong"]==int(old.sum())+c["hurt"]-c["fixed"],"Inconsistent error counts")
        c.update(better=int(c["fixed"]>c["hurt"]),worse=int(c["fixed"]<c["hurt"]))
        rows[k] = c
    return rows


def run():
    torch.set_num_threads(2)
    panel = ROOT/"flux"
    require(checksum(ROOT/"map-geometry.json")==TRIAL and checksum(panel/"gallery.json")==GALLERY,
            "Changed geometry controls")
    diag = parse(ROOT/"map-geometry.json")
    index,_ = map_index()
    require(checksum(map_aligned.OUT/"scores.json")==diag["aligned"], "Changed expert")
    base,rows = validation("land",training("land"))
    lookup = {(key(r),r["instruction"]):r for r in rows}
    stats = {k:Counter() for k in MODES}
    seen = set()
    for j,c in enumerate(parse(panel/"gallery.json")):
        require(not (ROOT/"stop").exists(),"Paused")
        record = parse(panel/f"{20*j}.counts.json")
        tile = record["tile"]
        r = lookup[tile,c["prompt"]]
        code = maps_for(tile,index)["rgb_vae"]
        plain,example = [colors(decode(c["raw"][k]))[0] for k in ("plain","example")]
        maps = dict(base=code,smooth=refine(code,np.zeros_like(code)),
                    rotated=refine(code,plain[::-1,::-1]),plain=refine(code,plain),
                    example=refine(code,example))
        y = target(base,r)
        require(record["label"]==j+1 and tile not in seen and c["image"]==url(rgb(base,r)[0])
                and c["label"]==url(paint(y)) and c["valid"]==url(y!=255),"Mismatched gallery")
        seen.add(tile)
        for k,count in evaluate(maps,y).items():
            stats[k].update(count)
    require(len(seen)==10 and all(stats["base"][k]==diag["rows"]["rgb_vae"][k]
            for k in ("valid","wrong")), "Changed map errors")
    result = dict(val=SAT_SHA,diagnostic=TRIAL,n=len(seen),window=9,
                  rows={k:scores(v) for k,v in stats.items()})
    path = ROOT/"map-edge-vote.json"
    if not path.exists():
        write(path,result)
    require(parse(path)==result,"Changed experiment")
    print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    run()
