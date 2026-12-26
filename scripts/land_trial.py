"""Per-tile inference, resumable checks and fixed satellite scoring for frozen class-map trials."""
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
import torch

from qwen_rs.diagnostics import edge_counts
from scripts.map_data import key, target, save_png, write
from scripts.map_specialist import score_land
from scripts.night import parse, require, checksum


def evaluate(nets,root,rows,out,forecast,guard,status):
    """forecast(images) gets image paths only and returns a map per arm."""
    arms = tuple(nets)
    require(arms and len(set(arms))==len(arms),"Expected unique frozen decoders")
    items = defaultdict(list)
    for r in rows:
        items[key(r)].append(r)
    require(len(rows)==1000 and len(items)==500 and all(r["split"]=="val" for r in rows),
            "Invalid validation data")
    for k,m in nets.items():
        m.eval()
        (out/k).mkdir(exist_ok=True)
    frozen = checksum(out/"inference.json")
    records = {}
    stats = {k:defaultdict(Counter) for k in arms}
    for i,(tile,rs) in enumerate(items.items(),1):
        guard()
        a,b = rs
        require(a["mask"]==b["mask"] and a["group"]==b["group"] and a["foreground"]!=b["foreground"],
                "Wrong pair of instructions")
        marker = out/f"{tile}.json"
        if not marker.exists():
            maps = forecast(a["images"])
            require(set(maps)==set(arms),"Missing branch")
            for k,m in maps.items():
                save_png(out/k/f"{tile}.png",m)
            write(marker,dict(config=frozen,sha={k:checksum(out/k/f"{tile}.png") for k in arms}))
        meta = parse(marker)
        require(meta["config"]==frozen,"Different inference weights")
        output = {}
        for k in arms:
            path = out/k/f"{tile}.png"
            records[k+tile] = checksum(path)
            require(meta["sha"][k]==records[k+tile],"Wrong grid digest")
            with Image.open(path) as im:
                code = torch.from_numpy(np.array(im))
            require(code.shape==(512,512) and code.dtype==torch.uint8 and code.max()<=10,"Invalid map")
            output[k] = code
        y = torch.from_numpy(target(root,a))
        valid = y!=255
        for r in rs:
            label = r["foreground"]
            g = y==label
            for k,m in output.items():
                p = m==label
                stats[k][label].update(edge_counts(p,g,valid))
                stats[k][label].update(n=1,empty=int(not g.any()),tp=int((p&g).sum()),
                    fp=int((p&~g&valid).sum()),fn=int((~p&g).sum()))
        if i==1 or i%20==0:
            status("validation",i,len(items))
    require(len(records)==len(arms)*500,"Missing maps")
    write(out/"predictions.json",records)
    results = {k:score_land(v) for k,v in stats.items()}
    write(out/"scores.json",dict(rows=results,n=len(rows),unique=len(items),plan=checksum(out/"plan.json"),
          weights=checksum(out/"epoch.pt"),index=checksum(out/"predictions.json")))
    status("complete",len(rows),len(rows),scores=checksum(out/"scores.json"),rows=results)
