"""Full satellite instruction panel. Cache only label-free CPU predictions for expert comparisons."""
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

from qwen_rs.data import read_inputs
from qwen_rs.model import decode
from qwen_rs.runtime import open_checkpoint
from scripts import atlas, map_aligned as aligned, sam_prior as prior, sam31_panel as sam
from scripts.map_data import DIGEST, ROOT, SAT, SAT_SHA, training, validation, write
from scripts.night import checksum, parse, require
from scripts.sam31 import Sam31, WEIGHT as SAM

OUT = ROOT/"registered"
PARTS = 4
N = 1000


def guard():
    require(not (ROOT/"stop").exists() and not (OUT/"stop").exists(), "Paused")
    require(shutil.disk_usage(OUT).free>=80*1024**3, "Insufficient disk")


def spec():
    guard()
    require(not torch.cuda.is_available(), "CPU only")
    require(parse(aligned.OUT/"plan.json")==aligned.plan(), "Aligned study changed")
    require(parse(sam.ROOT/"protocol.json")==parse(sam.ROOT/"summary.json")["protocol"]==sam.protocol(),
            "Different SAM study")
    require(all((atlas.ROOT/f"tiles.{s}.done").exists() for s in ("train","segment","change","legacy")) and
            parse(prior.PARENT/"checked.json")["sha256"]==checksum(prior.PARENT/"final/rs.safetensors")==prior.WEIGHT,
            "Unverified reference")
    paths = ["scripts/registered_panel.py","scripts/registered_score.py","scripts/sam_prior.py",
             "scripts/sam31.py","scripts/sam_refine.py","scripts/extension_scores.py","scripts/map_data.py",
             "qwen_rs/experts.py","qwen_rs/model.py","qwen_rs/data.py","qwen_rs/diagnostics.py"]
    return dict(train=DIGEST,val=SAT_SHA,qwen=prior.WEIGHT,sam=SAM,parts=PARTS,n=N,
                aligned=checksum(aligned.OUT/"plan.json"),features=checksum(aligned.OUT/"index.json"),
                sam_protocol=checksum(sam.ROOT/"protocol.json"),
                code={p:checksum(Path(p)) for p in paths})


def request(r):
    return dict(id=r["id"],prompt=r["instruction"],size=r["size"])


def old_predictions(rows):
    """Match the 200 frozen Qwen logits by full request signatures, never by class or score."""
    keys = {prior.signature(request(r)):j for j,r in enumerate(rows)}
    require(len(keys)==len(rows)==N,"Duplicate request")
    cached = {}
    parts = [parse(prior.ROOT/"priors"/f"part{i}.json") for i in range(prior.PARTS)]
    for i in range(200):
        path = prior.prior_path(i)
        sha = checksum(path)
        require(parts[i%prior.PARTS][str(i)]==sha==parse(sam.ROOT/"cases"/f"{i}.counts.json")["prior"],
                "Changed reference prior")
        with np.load(path,allow_pickle=False) as data:
            j = keys[str(data["key"])]
        require(str(j) not in cached, "Repeated prior")
        cached[str(j)] = dict(i=i,sha=sha)
    return cached


def panel(task):
    OUT.mkdir(parents=True,exist_ok=True)
    settings = spec()
    base,rows = validation("land",training("land"))
    require(base==SAT and len(rows)==N and all(r["size"]==[512,512] for r in rows) and
            sorted(Counter(r["instruction"] for r in rows).values())==[100]*10,"Inconsistent panel")
    path = OUT/"plan.json"
    if task=="prepare" and not path.exists():
        write(path,dict(spec=settings,cached=old_predictions(rows)))
    cfg = parse(path)
    require(cfg["spec"]==settings and len(cfg["cached"])==200, "Panel drift")
    return rows,cfg["cached"],checksum(path)


def artifact(j):
    return OUT/f"{j:04}.npz"


def read_prediction(j,r,digest):
    with np.load(artifact(j),allow_pickle=False) as a:
        z,edge = a["z"],a["edge"]
        require(str(a["key"])==prior.signature(request(r)) and str(a["plan"])==digest and
                z.shape==edge.shape==(512,512) and z.dtype==np.float32 and np.isfinite(z).all()
                and edge.dtype==bool, "Invalid registered prediction")
        return z,edge,str(a["route"])


@torch.inference_mode()
def worker(part,rows,cached,digest):
    require(part in range(PARTS), "Unknown worker")
    mark = OUT/f"worker{part}.json"
    if mark.exists():
        return
    net = segmenter = None
    results = {}
    # Spread cached and uncached requests evenly among CPU shards.
    for j in indices(part,cached):
        guard()
        path = artifact(j)
        r = rows[j]
        if not path.exists():
            inputs,size = read_inputs([SAT/p for p in r["images"]],768,True)
            require(tuple(r["size"])==size, "Image drift")
            req = request(r)
            if str(j) in cached:
                info = cached[str(j)]
                require(checksum(prior.prior_path(info["i"]))==info["sha"], "Prior digest mismatch")
                z,route = prior.load(info["i"],req)
            else:
                if net is None:
                    net,meta = open_checkpoint(prior.PARENT/"final",torch.device("cpu"))
                    require(meta["size"]==768 and meta["nir_mode"]=="rgb" and not meta["smoke"]
                            and net.spectral is None, "Unexpected Qwen setup")
                pred = net(prompt=req["prompt"],**inputs)
                route = pred["task"]
                z = np.full(size[::-1],-100.,dtype=np.float32)
                if route=="segment":
                    t = F.interpolate(pred["output"].float(),size[::-1],mode="bilinear",align_corners=False)[0,0]
                    require(torch.equal(t>=0,decode(pred,size)), "Different mask threshold")
                    z = t.numpy()
            edge = np.zeros_like(z,dtype=bool)
            if route=="segment":
                if segmenter is None:
                    segmenter = Sam31()
                image = inputs["native"][0].permute(1,2,0).contiguous().numpy()
                edge = segmenter.infer(z,[image],req["prompt"])[0]["edge"]
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f,key=prior.signature(req),plan=digest,z=z,edge=edge,route=route)
            tmp.replace(path)
        read_prediction(j,r,digest)
        results[str(j)] = checksum(path)
        if len(results)==1 or len(results)%10==0:
            print("Checked",part,len(results),flush=True)
    write(mark,results)


def indices(part,cached):
    old = sorted(map(int,cached))
    fresh = [j for j in range(N) if str(j) not in cached]
    return old[part::PARTS]+fresh[part::PARTS]


def checked(rows,cached,digest):
    require(old_predictions(rows)==cached, "Matched requests changed")
    hashes = {}
    for part in range(PARTS):
        chunk = parse(OUT/f"worker{part}.json")
        require(set(chunk)=={str(j) for j in indices(part,cached)}, "Shard mismatch")
        hashes.update(chunk)
    require(len(hashes)==N, "Incomplete panel")
    for j,r in enumerate(rows):
        require(checksum(artifact(j))==hashes[str(j)], "Prediction changed")
        read_prediction(j,r,digest)
    return hashes


def main(task):
    torch.set_num_threads(2)
    rows,cached,digest = panel(task)
    if task=="prepare":
        print("Ready",N,len(cached),digest,flush=True)
    elif task in ("verify","score"):
        hashes = checked(rows,cached,digest)
        if task=="verify":
            write(OUT/"index.json",hashes)
            print("Verified",len(hashes),flush=True)
        else:
            from scripts.registered_score import score
            require(hashes==parse(OUT/"index.json"), "Index changed")
            score(rows,cached,digest)
    else:
        worker(int(task),rows,cached,digest)


if __name__=="__main__":
    main(sys.argv[1])
