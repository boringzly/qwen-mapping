"""Post-hoc class errors and fixed displacement controls on the ten archived FLUX outputs."""
from collections import Counter

import numpy as np
from scipy import ndimage as ndi
import torch

from qwen_rs.diagnostics import boundaries, scores
from scripts import map_aligned
from scripts.map_copy_audit import decode
from scripts.map_data import ROOT, SAT, SAT_SHA, key, paint, rgb, target, training, validation, write
from scripts.map_flux import colors
from scripts.night import checksum, parse, require
from scripts.registered_score import map_index, maps_for
from scripts.sam_panel import url

GALLERY = "d0a088f85f93c178d0aa6debab15b55c82a82cc7df9e7921d31078bee8a0a85c"
MODES = ("plain","example","rgb","rgb_vae")
OFFSETS = [(0,0)]+[(dy*s,dx*s) for s in (4,16) for dy,dx in ((-1,0),(1,0),(0,-1),(0,1))]


def edges(a,valid):
    return boundaries(torch.from_numpy(a.copy()),torch.from_numpy(valid)).bool().numpy()


def measure(code,y,on_palette=None):
    require(code.shape==y.shape and code.ndim==2 and code.dtype==y.dtype==np.uint8 and
            code.max()<=10 and ((y<=10)|(y==255)).all(),"Wrong codes")
    valid = y!=255
    p,g = edges(code,valid),edges(y,valid)
    # Keep scoring positions fixed across offsets. 16 pixels + 2 tolerance + 1 transition.
    safe = ndi.minimum_filter(valid,size=39,mode="constant",cval=0)
    require(safe.any(),"No common comparison area")
    near_g,near_p = (ndi.maximum_filter(a,5) for a in (g,p))
    table = []
    for shift in OFFSETS:
        moved = np.roll(p,shift,axis=(0,1))
        close = np.roll(near_p,shift,axis=(0,1))
        table.append(Counter(pred_edges=int((moved&safe).sum()),gold_edges=int((g&safe).sum()),
                             pred_hit=int((moved&near_g&safe).sum()),gold_hit=int((g&close&safe).sum())))
    core = ~ndi.maximum_filter(g|~valid,17,mode="constant",cval=1)
    require(core.dtype==np.bool_ and not (core&~valid).any(),"Invalid interior mask")
    wrong = valid&(code!=y)
    stats = Counter(valid=int(valid.sum()),wrong=int(wrong.sum()),interior=int(core.sum()),
                    interior_wrong=int((wrong&core).sum()))
    if on_palette is not None:
        require(on_palette.shape==y.shape and on_palette.dtype==bool,"Invalid color confidence")
        stats.update(close=int((valid&on_palette).sum()),close_wrong=int((wrong&on_palette).sum()))
    return stats,table


def run():
    torch.set_num_threads(2)
    folder = ROOT/"flux"
    ref = parse(folder/"summary.json")
    require(ref["gallery"]==checksum(folder/"gallery.json")==GALLERY and
            ref["unique"]==178 and ref["n"]==200,"Different archived maps")
    base,rows = validation("land",training("land"))
    require(base==SAT, "Wrong validation partition")
    lookup = {(key(r),r["instruction"]):r for r in rows}
    index,_ = map_index()
    totals = {k:Counter() for k in MODES}
    tables = {k:[Counter() for _ in OFFSETS] for k in MODES}
    seen = set()
    for j,c in enumerate(parse(folder/"gallery.json")):
        record = parse(folder/f"{20*j}.counts.json")
        tile = record["tile"]
        r = lookup[tile,c["prompt"]]
        maps,close = maps_for(tile,index),{}
        for k in ("plain","example"):
            maps[k],close[k] = colors(decode(c["raw"][k]))
            require(np.array_equal(paint(maps[k]),decode(c["maps"][k])) and
                    float(close[k].mean())==record["coverage"][k],"Incorrect palette conversion")
        y = target(base,r)
        valid = y!=255
        require(record["index"]==20*j and r["foreground"]==record["label"]==j+1 and tile not in seen
                and c["image"]==url(rgb(base,r)[0]) and c["valid"]==url(valid)
                and c["label"]==url(paint(y)),"Gallery mismatch")
        seen.add(tile)
        for k,code in maps.items():
            if k in close:
                hist = np.bincount(y[valid].astype(int)*11+code[valid],minlength=121).reshape(11,11)
                require(hist.tolist()==record["dense"][k],"Original confusion counts changed")
            stats,grid = measure(code,y,close.get(k))
            totals[k].update(stats)
            for t,v in zip(tables[k],grid,strict=True):
                t.update(v)
    require(len(seen)==10, "Incomplete gallery")
    for k in MODES:
        totals[k]["displacement"] = [scores(v) for v in tables[k]]
    data = dict(gallery=GALLERY,aligned=checksum(map_aligned.OUT/"scores.json"),val=SAT_SHA,
                n=len(seen),offsets=OFFSETS,rows=totals)
    path = ROOT/"map-geometry.json"
    if not path.exists():
        write(path,data)
    require(parse(path)==dict(data,offsets=[list(x) for x in OFFSETS]),"Changed geometry summary")
    print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    run()
