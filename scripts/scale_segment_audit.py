"""Rebuild the early or full 4B segmentation comparison independently of the live report."""
import argparse
import numpy as np
import torch

from scripts import scale
from scripts.extension_eval import LABELS, PHASES
from scripts.extension_scores import masks, paired_masks
from scripts.map_data import ROOT, SAT_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.overnight import FOCUS
from scripts.weekend_report import read_phase

NAMES = ("tiles","adapt","adapt_query")
ALL = ("tiles","expanded","uniform","adapt","adapt_query")


def compare(full=False):
    torch.set_num_threads(2)
    require(not torch.cuda.is_available(),"Run on CPU")
    names = ALL if full else NAMES
    pairs = tuple((a,b) for a,b in scale.PAIRS if a in names and b in names)
    require(set(pairs)=={("tiles",k) for k in names[1:]}|set(zip(names[1:],names[2:])),
            "Unmatched comparison chain")
    scale.validate()
    validation("land",training("land"))
    report = parse(scale.ROOT/"summary.json")
    require(parse(scale.ROOT/"ready.json")==scale.expected(),"Inconsistent scale plan")
    groups = {v:{} for v in ("satellite","satellite_alt")}
    truth,rows = {},{}
    for name in names:
        root = scale.REFS.get(name,scale.ROOT)
        require(all((root/f"{name}.{p}.done").exists() for p in ("train","segment")), "Unfinished run")
        rec = parse(root/name/"checked.json")
        sha = rec["sha256"]
        require(checksum(root/name/"final/rs.safetensors")==sha, "Weight drift")
        if root==scale.ROOT:
            require(rec==scale.verified(name),"Unverified scale checkpoint")
        verified = read_phase(name,"segment",sha,root=root)
        current = parse(root/"summary.json")["rows"][name]
        require(current["sha256"]==sha and all(current[k]==v for k,v in verified.items()),"Score mismatch")
        path = root/"scores"/name
        out = rows[name] = dict(weights=sha,results={v:checksum(path/(v+".json")) for v in PHASES})
        for v in ("satellite","satellite_alt","broad","aerial","aerial_alt"):
            raw = parse(path/(v+".json"))
            family = v.split("_")[0]
            s,regions,gold = masks(raw,LABELS[family])
            require(gold==truth.setdefault(family,gold),"Changed reference pixels")
            m = raw["metrics"]["segment/default"]
            out[v] = dict(n=s["n"],routed=s["routed"],macro=s["macro"],edge=s["edge"],
                          empty_fp=m["empty_fp"],empty_area=s["empty_area"],empty_errors=m["empty_errors"],
                          route=raw["true_by_predicted"]["segment"],
                          by_class={k:[x["iou"],x["edge"],x["routed"],x["n"]] for k,x in s["classes"].items()})
            if v in groups:
                require(len(regions)==79 and raw["manifest"]==SAT_SHA and s["n"]==1000,"Unexpected satellite set")
                groups[v][name] = regions
                out[v]["seven"] = [float(np.mean([s["classes"][k][f] for k in FOCUS])) for f in ("iou","edge")]
    effects = {v:paired_masks(g,FOCUS,names=names,contrasts=pairs) for v,g in groups.items()}
    require(all(report["focus"][k]==v for k,v in effects["satellite"].items()),"Bootstrap drift")
    first = ROOT/"scale-segment-audit.json"
    if full and first.exists():
        require(checksum(first)=="36f935daa340d658099ddcc44bb4e675f2bd416e52fb7d87aaa20973be07aee6",
                "Unverified first study")
        early = parse(first)
        require(all(rows[k]==early["rows"][k] for k in NAMES) and
                all(effects[v][k]==value for v,items in early["effects"].items() for k,value in items.items()),
                "Original comparison drift")
    return dict(train_scale=scale.DIGEST,val=SAT_SHA,groups=79,unique=500,n=1000,labels=list(FOCUS),
                rows=rows,effects=effects)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true",help="Verify the four runs plus tiles, including the paired chain")
    full = parser.parse_args().full
    results = compare(full)
    path = ROOT/("scale-segment-full.json" if full else "scale-segment-audit.json")
    if path.exists():
        require(parse(path)==results,"Previous audit changed")
    else:
        write(path,results)
    print("Verified",checksum(path))
