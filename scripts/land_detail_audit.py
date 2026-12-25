"""Recheck frozen multiscale land maps against the original encoder and Qwen controls."""
import argparse
from itertools import combinations

import numpy as np
from PIL import Image
import torch

from scripts import land_detail as detail
from scripts.aligned_audit import compare_maps
from scripts.aligned_gallery import errors
from scripts.map_data import ROOT, SAT, SAT_SHA, DIGEST, key, paint, rgb, target, training, validation, write
from scripts.night import checksum, parse, require
from scripts.registered_score import map_index, maps_for
from scripts.sam_panel import url


def checked(study,build,steps,expected):
    path = study.OUT
    plan = parse(path/"plan.json")
    report = parse(path/"scores.json")
    status = parse(path/"status.json")
    require(plan==study.plan() and checksum(path/"plan.json")==expected and
            status["stage"]=="complete" and status["scores"]==checksum(path/"scores.json")
            and status["plan"]==report["plan"]==expected and status["rows"]==report["rows"]
            and status["train"]==DIGEST and status["val"]==SAT_SHA and status["n"]==report["n"]==1000
            and report["unique"]==500 and report["index"]==checksum(path/"predictions.json")
            and set(report["rows"])==set(study.ARMS), "Incomplete or wrong study")
    marker = path/"inference.json"
    require(parse(marker)==dict(weights=checksum(path/"epoch.pt"),plan=expected) and
            report["weights"]==checksum(path/"epoch.pt"), "Changed frozen model")
    state = torch.load(path/"epoch.pt",map_location="cpu",weights_only=True)
    require(state["plan"]==plan and state["epoch"]==study.EPOCHS, "Unfinished training")
    for name in study.ARMS:
        net = build(name)
        net.load_state_dict(state["models"][name],strict=True)
        require(all(torch.isfinite(t).all() for t in net.state_dict().values()) and
                sum(p.numel() for p in net.parameters())==plan["params"] and
                len(state["opts"][name]["state"])==len(list(net.parameters())) and
                all(float(x["step"])==steps for x in state["opts"][name]["state"].values()),
                "Unverified parameter state")
    index = parse(path/"predictions.json")
    require(len(index)==len(study.ARMS)*500, "Wrong prediction count")
    frozen = checksum(marker)

    def read(tile):
        meta = parse(path/(tile+".json"))
        require(meta["config"]==frozen, "Prediction from other weights")
        codes = {}
        for name in study.ARMS:
            p = path/name/(tile+".png")
            require(checksum(p)==index[name+tile]==meta["sha"][name], "Changed map")
            with Image.open(p) as src:
                a = np.array(src)
            require(a.dtype==np.uint8 and a.shape==(512,512) and a.max()<=10, "Invalid class map")
            codes[name] = a
        return codes
    return read,report["rows"]


def gallery(rows,read,arms,summary,path):
    base = ROOT/"flux"
    source = base/"gallery.json"
    require(checksum(source)==parse(base/"summary.json")["gallery"], "Changed gallery")
    cases = parse(source)
    lookup = {(key(r),r["instruction"]):r for r in rows}
    items = []
    for j,case in enumerate(cases):
        rec = parse(base/f"{j*20}.counts.json")
        tile,label = rec["tile"],rec["label"]
        r = lookup[tile,case["prompt"]]
        maps = read(tile)
        y = target(SAT,r)
        g,valid = y==label,y!=255
        require(label==j+1==r["foreground"] and case["image"]==url(rgb(SAT,r)[0])
                and case["label"]==url(paint(y)) and case["truth"]==url(g) and
                case["valid"]==url(valid), "Unmatched demonstration")
        items.append(dict(prompt=case["prompt"],arms={
            name:dict(map=url(paint(maps[name])),mask=url((maps[name]==label)&valid),
                      errors=errors(maps[name]==label,g,valid)) for name in arms}))
    require(len(items)==10, "Incomplete display")
    write(path,dict(gallery=checksum(source),scores=summary["scores"],items=items))
    print("Gallery",checksum(path),flush=True)


def audit(fusion=False):
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available(),"Use the CPU image without -O")
    tr = training("land")
    base,rows = validation("land",tr)
    if fusion:
        from scripts import land_fusion as study
        stem = "land-fusion"
        read,controls = checked(study,study.Fusion,study.STEPS,
            "e168afb59198cb9df9c4ab3b7c05ede42d2348c38a460e878704d882c7419a22")
        vision = study.visual
        qwen = study.index(tr)
        state = torch.load(study.OUT/"epoch.pt",map_location="cpu",weights_only=True)
        require(state["qwen"]==checksum(vision.OUT/"index.json"),"Image feature index changed")
        for r in tr:
            path = vision.artifact(r)
            require(parse(path.with_suffix(".json"))==dict(plan=study.CACHE,key=key(r),sha=qwen[key(r)])
                    and checksum(path)==qwen[key(r)], "Unmatched Qwen training features")
    else:
        study = detail
        stem = "land-detail"
        read,controls = checked(study,lambda _:detail.LandDecoder(),9104,
            "bb3bf72cd776153aef41072aff149211d6c66c688346255a538bce8303d54b4a")
    index,ref = map_index()
    features = parse(detail.base.OUT/"index.json")
    require(len(features)*2==len(tr)==9100, "Missing feature cache")
    for i in range(0,len(tr),2):
        path = detail.base.OUT/"features"/f"{i}.npy"
        require(features[str(i)]==checksum(path) and parse(path.with_suffix(".json"))==
                dict(keys=[key(r) for r in tr[i:i+2]],sha=features[str(i)]), "Unmatched training features")
    controls = dict(rgb_vae=ref["rgb_vae"],**{k:controls[k] for k in study.ARMS})
    def all_maps(tile):
        return dict(rgb_vae=maps_for(tile,index)["rgb_vae"],**read(tile))
    pairs = list(combinations(["tiles",*controls],2))
    summary = compare_maps(study.OUT,base,rows,controls,all_maps,pairs)
    summary["reference"] = checksum(detail.base.OUT/"scores.json")
    gallery(rows,read,study.ARMS,summary,ROOT/f"private-{stem}.json")
    path = ROOT/f"{stem}-audit.json"
    write(path,summary)
    print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion",action="store_true",help="Use the finished three-arm Qwen/FLUX study.")
    audit(parser.parse_args().fusion)
