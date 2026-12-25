"""Class-exclusive SAM 3.1 repairs of frozen RGB fusion maps. No prompts from labels."""
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from scripts.map_data import ROOT, DIGEST, SAT, SAT_SHA, training, validation, key, rgb, target, write, save_png
from scripts.night import parse, checksum, require
from scripts.sam31 import Sam31, WEIGHT, normalized_box
from scripts.sam_refine import iou, prompts

BASE = ROOT/"land-fusion"
OUT = ROOT/"fusion-sam"
WEIGHTS = "22c85a413af03a8d7f708ff57e16b4ed0ac173f25b33720163daf21272c79411"
FROZEN = "e168afb59198cb9df9c4ab3b7c05ede42d2348c38a460e878704d882c7419a22"
ARMS = ("expand","mutual")
PARTS = 2


def guard():
    require(not torch.cuda.is_available() and shutil.disk_usage(ROOT).free>80*1024**3 and
            not any((d/"stop").exists() for d in (ROOT,BASE,OUT)), "Paused, wrong device or low disk")


def repair(code,proposals):
    """Keep the owner on ties or if its own SAM mask defends it. Never edit interiors."""
    require(code.ndim==2 and code.dtype==np.uint8 and code.max()<=10, "Invalid class map")
    owner = np.zeros(code.shape,bool)
    keep = np.zeros_like(owner)
    strength = np.zeros(code.shape,np.float64)
    winner = code.copy()
    tied = np.zeros_like(owner)
    stats = Counter(proposed=0,accepted=0)
    for label,region,mask,score in proposals:
        require(0<=label<=10 and mask.dtype==region.dtype==bool and mask.shape==region.shape==code.shape
                and region.any() and (code[region]==label).all() and 0<=score<=1, "Invalid SAM candidate")
        stats["proposed"] += 1
        match = iou(region,mask)
        if match<.4 or score<.65:
            continue
        stats["accepted"] += 1
        owner |= region
        local = mask & ndi.maximum_filter(region,size=9)
        keep |= local & (code==label)
        claim = local & (code!=label)
        confidence = match*score
        stronger = claim & (confidence>strength)
        tied |= claim & (confidence==strength) & (winner!=label)
        tied[stronger] = False
        strength[stronger] = confidence
        winner[stronger] = label
    take = (strength>0) & ~tied & ~keep
    result = dict(expand=np.where(take,winner,code),mutual=np.where(take&owner,winner,code))
    stats.update(expand=int(take.sum()),mutual=int((take&owner).sum()))
    return result,stats


@torch.inference_mode()
def infer(net,image,code):
    """Encode each image once. Request boxes solely from connected predicted regions."""
    require(image.shape==(*code.shape,3) and image.dtype==np.uint8, "Wrong input")
    h,w = code.shape
    with torch.autocast("cpu",dtype=torch.bfloat16):
        ctx = net.proc.set_image(Image.fromarray(image))

        def proposals():
            for label in np.unique(code):
                for region,box,_,_ in prompts(np.where(code==label,1.,-1.),False):
                    net.proc.reset_all_prompts(ctx)
                    result = net.proc.add_geometric_prompt(box=normalized_box(box,w,h),label=True,state=ctx)
                    masks,scores = net._read(result,(h,w))
                    if len(scores):
                        best = max(range(len(scores)),key=lambda j:iou(region,masks[j])*float(scores[j]))
                        yield int(label),region,masks[best],float(scores[best])
                    else:
                        yield int(label),region,np.zeros_like(region),0.
        return repair(code,proposals())


def setup(create=False):
    guard()
    _,rows = validation("land",training("land"))
    tiles = {}
    for r in rows:
        tiles.setdefault(key(r),r)
    scores = parse(BASE/"scores.json")
    require(checksum(BASE/"epoch.pt")==WEIGHTS==scores["weights"] and
            checksum(BASE/"plan.json")==FROZEN==scores["plan"] and
            parse(BASE/"inference.json")==dict(weights=WEIGHTS,plan=FROZEN) and
            checksum(BASE/"predictions.json")==scores["index"] and
            parse(ROOT/"land-fusion-audit.json")["scores"]==checksum(BASE/"scores.json"),
            "Changed fusion input")
    code = {p:checksum(Path(p)) for p in ("scripts/fusion_sam.py","scripts/sam31.py","scripts/sam_refine.py",
            "scripts/aligned_audit.py","scripts/land_detail_audit.py","scripts/map_data.py","qwen_rs/diagnostics.py")}
    plan = dict(teacher=WEIGHTS,source=FROZEN,index=scores["index"],train=DIGEST,val=SAT_SHA,
                n=len(rows),unique=len(tiles),parts=PARTS,arms=list(ARMS),sam=WEIGHT,code=code,
                radius=4,score=.65,match=.4,boxes=8,threads=6)
    path = OUT/"plan.json"
    if create:
        for arm in ARMS:
            (OUT/arm).mkdir(parents=True,exist_ok=True)
        if not path.exists():
            write(path,plan)
    require(plan==parse(path), "Changed SAM study")
    return rows,tiles,parse(BASE/"predictions.json"),checksum(path)


def load(path,sha):
    require(checksum(path)==sha, "Changed prediction")
    with Image.open(path) as image:
        a = np.array(image)
    require(a.shape==(512,512) and a.dtype==np.uint8 and a.max()<=10, "Invalid prediction")
    return a


def read(tile,index,plan,source):
    mark = parse(OUT/(tile+".json"))
    require(mark["plan"]==plan and mark["source"]==index["joint"+tile], "Inconsistent cache")
    arms = {k:load(OUT/k/(tile+".png"),mark["sha"][k]) for k in ARMS}
    require(np.all((arms["mutual"]==source)|(arms["mutual"]==arms["expand"])), "Conflicting edits")
    for k,code in arms.items():
        diff = code!=source
        require(int(diff.sum())==mark["stats"][k],"Wrong edit count")
        for label in np.unique(code[diff]):
            require(not ((code==label)&~ndi.maximum_filter(source==label,size=9)).any(),"Edit outside band")
    return arms,mark


def worker(part,tiles,index,plan):
    require(part in range(PARTS),"Invalid shard")
    net = None
    record = {}
    for tile in sorted(tiles)[part::PARTS]:
        guard()
        path = OUT/(tile+".json")
        sha = index["joint"+tile]
        source = load(BASE/"joint"/(tile+".png"),sha)
        if not path.exists():
            if net is None:
                net = Sam31()
            maps,stats = infer(net,rgb(SAT,tiles[tile])[0],source)
            hashes = {}
            for k,code in maps.items():
                dest = OUT/k/(tile+".png")
                save_png(dest,code)
                hashes[k] = checksum(dest)
            write(path,dict(plan=plan,source=sha,sha=hashes,stats=stats))
        read(tile,index,plan,source)
        record[tile] = checksum(path)
        if len(record)==1 or len(record)%5==0:
            write(OUT/f"part{part}.status.json",dict(plan=plan,n=len(record),total=500//PARTS))
            print("Checked",part,len(record),flush=True)
    write(OUT/f"part{part}.json",record)


def score(rows,tiles,index,plan):
    from qwen_rs.diagnostics import edge_counts
    from scripts import land_fusion as fusion
    from scripts.aligned_audit import compare_maps
    from scripts.land_detail_audit import checked, gallery
    from scripts.map_specialist import score_land
    get,reference = checked(fusion,fusion.Fusion,fusion.STEPS,FROZEN)
    shards = [parse(OUT/f"part{i}.json") for i in range(PARTS)]
    require(all(sorted(shard)==sorted(tiles)[i::PARTS] for i,shard in enumerate(shards)), "Incomplete SAM run")
    marks = {k:v for shard in shards for k,v in shard.items()}

    def predictions(tile):
        guard()
        require(checksum(OUT/(tile+".json"))==marks[tile], "Changed shard")
        source = get(tile)["joint"]
        maps,_ = read(tile,index,plan,source)
        return dict(joint=source,**maps)

    items = defaultdict(list)
    for r in rows:
        items[key(r)].append(r)
    counts = {k:defaultdict(Counter) for k in ARMS}
    proposals = Counter()
    for tile,pair in items.items():
        out = predictions(tile)
        proposals.update(parse(OUT/(tile+".json"))["stats"])
        # All 500 predictions are published and hashed before the first label is read.
        y = torch.from_numpy(target(SAT,pair[0]))
        valid = y!=255
        for r in pair:
            c = r["foreground"]
            g = y==c
            for k in ARMS:
                pred = torch.from_numpy(out[k])==c
                counts[k][c].update(edge_counts(pred,g,valid))
                counts[k][c].update(n=1,empty=int(not g.any()),tp=int((pred&g).sum()),
                                    fp=int((pred&~g&valid).sum()),fn=int((~pred&g).sum()))
    refs = dict(joint=reference["joint"],**{k:score_land(v) for k,v in counts.items()})
    summary = compare_maps(BASE,SAT,rows,refs,predictions,[("joint",k) for k in ARMS]+[ARMS])
    require(summary["rows"]["joint"]==parse(ROOT/"land-fusion-audit.json")["rows"]["joint"],
            "Original map mismatch")
    write(OUT/"index.json",marks)
    summary.update(plan=plan,sam=WEIGHT,index=checksum(OUT/"index.json"),edits=proposals)
    gallery(rows,predictions,ARMS,summary,OUT/"private-gallery.json")
    summary["gallery"] = checksum(OUT/"private-gallery.json")
    write(OUT/"audit.json",summary)
    print("Verified",checksum(OUT/"audit.json"),flush=True)


def main(task):
    torch.set_num_threads(2 if task=="score" else 6)
    rows,tiles,index,plan = setup(task=="prepare")
    if task=="prepare":
        print("Ready",plan,flush=True)
    elif task=="score":
        score(rows,tiles,index,plan)
    else:
        worker(int(task),tiles,index,plan)


if __name__=="__main__":
    main(sys.argv[1])
