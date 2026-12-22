"""Small paired validation panel, kept separate from the primary comparisons."""
from collections import defaultdict
import hashlib
import json
import random

import torch
from qwen_rs.data import Instructions
from qwen_rs.runtime import evaluate, open_checkpoint
from scripts.extension_eval import LABELS, DATA, PARENT, audit
from scripts.extension_scores import masks
from scripts.night import EVAL, read, checksum, check_val, atomic, require
from scripts.refine import ROOT


def panel():
    sat = DATA/"satellite"
    cd, digest, n = EVAL["change"]
    check_val(sat,audit()["validation"]["satellite"])
    check_val(cd,digest)
    a,b = (Instructions(folder,"val",768,True) for folder in (sat,cd))
    rng = random.Random(1221)
    groups = defaultdict(list)
    for i,(r,*_) in enumerate(a.items):
        groups[int(r["foreground"])].append(i)
    require(len(a)==1000 and len(b)==n==22248 and len(groups)==10,"Unexpected validation size")
    seg = [i for k in range(1,11) for i in rng.sample(sorted(groups[k]),20)]
    # Only ground-truth area and stable IDs determine membership. No scores or rankings.
    lookup = {r["id"]:i for i,(r,*_) in enumerate(b.items)}
    buckets = [[],[],[]]
    for r in read(PARENT/"change/review.jsonl"):
        p = r["positive"]
        if p*100<=r["pixels"]:
            buckets[0 if not p else 1 if 1000*p<=r["pixels"] else 2].append(lookup[r["id"]])
    require(list(map(len,buckets))==[12603,803,3161],"Area strata changed")
    pairs = [i for group,size in zip(buckets,(160,96,128),strict=True) for i in rng.sample(sorted(group),size)]
    ids = [ds.items[i][0]["id"] for ds,idx in ((a,seg),(b,pairs)) for i in idx]
    require(len(set(ids))==584,"Duplicate sample")
    def stream():
        for i in seg:
            sample = a[i]
            row = a.items[i][0]
            sample["source"] = str(row["foreground"])+"@"+row["group"]
            yield sample
        for i in pairs:
            yield b[i]
    return stream(),hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def measure(name,folder,sha, *, results_root=ROOT):
    require(checksum(folder/"final/rs.safetensors")==sha,"Weight drift")
    samples,manifest = panel()
    device = torch.device("cuda")
    net,meta = open_checkpoint(folder/"final",device)
    require(meta["size"]==768 and not meta["smoke"] and net.spectral is None,"Expected 4B RGB")
    result = evaluate(net,samples,device,.3,review=True,diagnostics=True)
    seg = masks(result,LABELS["satellite"])[0]
    cd = result["metrics"]["change/default"]
    rows = result["review"]
    small = [r for r in rows if 0<100*r["positive"]<=r["pixels"]]
    tiny = [r for r in small if 1000*r["positive"]<=r["pixels"]]
    require(seg["n"]==200 and cd["n"]==len(rows)==384 and cd["empty"]==160 and
            len(small)==224 and len(tiny)==96,"Incomplete panel")
    t,f,n = (sum(r[k] for r in small) for k in ("tp","fp","fn"))
    record = dict(sha256=sha,panel=manifest,macro=seg["macro"],edge=seg["edge"],small=t/(t+f+n),
                  precision=t/max(1,t+f),recall=t/(t+n),miss=sum(not r["tp"] for r in small),
                  tiny_miss=sum(not r["tp"] for r in tiny),empty=cd["empty_false_pixel_rate"],
                  routed=seg["routed"]+cd["routed"])
    path = results_root/(name+".panel.json")
    atomic(path,json.dumps(record,allow_nan=False))
    atomic(path.with_suffix(".sha256"),checksum(path))
    print(name,record,flush=True)
