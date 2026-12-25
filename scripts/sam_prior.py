"""Cache RGB-only 4B logits on the frozen 584-case panel, in a private run directory."""
import argparse
import hashlib
import json
from pathlib import Path
import os

import numpy as np
import torch
from torch.nn import functional as F

from qwen_rs.data import model_inputs
from qwen_rs.model import decode
from qwen_rs.runtime import open_checkpoint
from scripts import atlas, refine_panel
from scripts.night import atomic, checksum, parse, require
from scripts.refine_report import PANEL

ROOT = Path("runs/sam-v1")
PARENT = atlas.ROOT/"tiles"
WEIGHT = "03fd3a3648db0da880f6b0b1646d3e6ba4cc8537c7f3a7d39bc95abc806985e7"
SIZE = 584
PARTS = 4


def signature(sample):
    return hashlib.sha256(json.dumps([sample["id"],sample["prompt"],sample["size"]],
                                      ensure_ascii=False).encode()).hexdigest()


def stream():
    cases, manifest = refine_panel.panel()
    require(manifest == PANEL,"Changed panel")
    yield from enumerate(cases)


def prior_path(i):
    return ROOT/"priors"/f"{i:04}.npz"


def load(i,sample):
    with np.load(prior_path(i),allow_pickle=False) as f:
        z = f["z"]
        require(str(f["key"])==signature(sample) and str(f["weight"])==WEIGHT and str(f["panel"])==PANEL
                and z.dtype==np.float32 and z.shape==tuple(sample["size"][::-1]) and np.isfinite(z).all(),
                "Inconsistent prior")
        return z, str(f["route"])


@torch.inference_mode()
def produce(part):
    require(part in range(PARTS),"Unknown part")
    require(checksum(PARENT/"final/rs.safetensors")==parse(PARENT/"checked.json")["sha256"]==WEIGHT,
            "Different 4B model")
    require(all((atlas.ROOT/f"tiles.{phase}.done").is_file() for phase in ("train","segment","change","legacy")),
            "Unverified reference")
    dest = ROOT/"priors"
    dest.mkdir(exist_ok=True,parents=True)
    marker = dest/f"part{part}.json"
    require(not marker.exists(),"Already completed")
    net,meta = open_checkpoint(PARENT/"final",torch.device("cpu"))
    require(meta["size"]==768 and meta["nir_mode"]=="rgb" and not meta["smoke"], "Expected 4B RGB")
    records = {}
    for i,sample in stream():
        if i%PARTS != part:
            continue
        path = prior_path(i)
        if not path.exists():
            pred = net(prompt=sample["prompt"],**model_inputs(sample,net.device))
            route = pred["task"]
            if route == sample["task"]:
                z = F.interpolate(pred["output"].float(),sample["size"][::-1],
                                  mode="bilinear",align_corners=False)[0,0]
                require(torch.equal(z>=0,decode(pred,sample["size"])),"Baseline mismatch")
            else:
                z = torch.full(sample["size"][::-1],-100.)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                np.savez(f,z=z.numpy(),key=signature(sample),route=route,weight=WEIGHT,panel=PANEL)
            tmp.replace(path)
        load(i,sample)
        records[str(i)] = checksum(path)
        if len(records)%10==0 or len(records)==1:
            print("Qwen CPU",part,len(records),flush=True)
    require(set(records)=={str(i) for i in range(part,SIZE,PARTS)},"Incomplete prior shard")
    atomic(marker,json.dumps(records))
    print("Complete",part,len(records),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part",type=int)
    produce(cli.parse_args().part)
