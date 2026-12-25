"""Training-only CPU diagnostic. Count same-forward threshold flips, not validation scores."""
from collections import Counter, defaultdict
import argparse
import json
import random

import torch
from PIL import Image

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.runtime import open_checkpoint
from scripts import cascade, query, zoom
from scripts.night import checksum, parse, require
from scripts.overnight import FOCUS


def select(data):
    """Two positive instructions per focus class and 7 small, 7 negative A pairs."""
    available = Counter({**dict.fromkeys(FOCUS,2), "small":7, "empty":7})
    order = list(range(len(data)))
    random.Random(1225).shuffle(order)
    for idx in order:
        r = data.items[idx][0]
        if r["dataset"] not in ("land-cover-v2","cd"):
            continue
        if r["dataset"]=="land-cover-v2" and not available[r["query"]]:
            continue
        with Image.open(data.root/r["mask"]) as mask:
            area = mask.histogram()[r["foreground"]]
            if r["dataset"]=="cd":
                if 100*area > mask.width*mask.height:
                    continue
                key = "small" if area else "empty"
            else:
                if not area:
                    continue
                key = r["query"]
        if available[key]:
            available[key] -= 1
            yield idx
        if not any(available.values()):
            break
    require(not any(available.values()),"Insufficient training probe cases")


def flips(a,b,valid):
    require(a.shape==b.shape==valid.shape and torch.isfinite(a).all() and torch.isfinite(b).all(),
            "Invalid branch outputs")
    x, y = (t[valid] >= 0 for t in (a,b))
    return Counter(samples=1,pixels=x.numel(),before=int(x.sum()),after=int(y.sum()),
                   added=int((~x & y).sum()),removed=int((x & ~y).sum()),
                   abs_logit=float((a[valid]-b[valid]).abs().sum()))


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",choices=["combined","semantic","transport","adapt_query"])
    name = cli.parse_args().model
    if name=="adapt_query":
        from scripts import scale as study
    else:
        study = cascade if name=="combined" else query
    folder = study.ROOT/name
    require((study.ROOT/(name+".train.done")).is_file() and study.verified(name)==parse(folder/"checked.json"),
            "Unverified model")
    src, digest = zoom.data("fresh")
    require(checksum(src/zoom.TRAIN)==digest,"Changed probe data")
    data = Instructions(src,"train",768,True)
    net,_ = open_checkpoint(folder/"final",torch.device("cpu"))
    observed = {}
    def capture(key):
        def hook(module,inputs,outputs):
            if key=="query_decoder":
                a = inputs[4]
            else:
                a = inputs[-1]
            observed[key] = (a, outputs[0] if isinstance(outputs,tuple) else outputs)
        return hook
    keys = ("region_decoder","change_cascade","change_verifier","query_decoder","mask_flow")
    for k in keys:
        if getattr(net,k) is not None:
            getattr(net,k).register_forward_hook(capture(k))
    totals = defaultdict(Counter)
    for idx in select(data):
        sample = data[idx]
        observed.clear()
        pred = net(prompt=sample["prompt"],**model_inputs(sample,net.device))
        require(pred["task"]==sample["task"] and observed,"Unexpected route")
        valid = sample["target"]>=0
        for k,(a,b) in observed.items():
            totals[sample["task"]+"/"+k].update(flips(a,b,valid))
    for r in totals.values():
        r["fraction_flipped"] = (r["added"]+r["removed"])/r["pixels"]
        r["mean_abs_logit"] = r.pop("abs_logit")/r["pixels"]
    print(json.dumps(dict(name=name,training_only=True,diagnostics=totals),indent=2))


if __name__=="__main__":
    main()
