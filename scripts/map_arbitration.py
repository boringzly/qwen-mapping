"""Preregistered, read-only comparison of RGB map experts with Qwen and SAM arbitration."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

from qwen_rs.experts import land_query
from qwen_rs.land_vote import decide
from qwen_rs.landcover import LABELS
from scripts import land_fusion as fusion, registered_panel as reg
from scripts.extension_scores import FIELDS, paired_masks
from scripts.land_detail_audit import checked
from scripts.map_data import ROOT, DIGEST, SAT, SAT_SHA, key, target, write
from scripts.map_specialist import score_land
from scripts.night import checksum, parse, require
from scripts.overnight import FOCUS
from scripts.sam_panel import evaluate

OUT = ROOT/"arbitration"
PANEL = "1d87c1a7661093302068d2d385a9c20ec908c6d35c6236f7d1dd0a46afd241ca"
FUSION = "e168afb59198cb9df9c4ab3b7c05ede42d2348c38a460e878704d882c7419a22"
MODES = ("base","sam","vae","qwen","joint","vote","ask","ask_sam")
TESTS = ("vote","ask","ask_sam")
PAIRS = [(k,t) for k in ("base","joint") for t in TESTS] + [
    ("vote","ask"),("vote","ask_sam"),("ask","ask_sam")]


def guard():
    reg.guard()
    require(not (OUT/"stop").exists() and not (fusion.OUT/"stop").exists(), "Paused")


def prepare(create):
    guard()
    require(not torch.cuda.is_available() and checksum(fusion.OUT/"plan.json")==FUSION and
            parse(fusion.OUT/"plan.json")==fusion.plan(), "Changed frozen feature experiment")
    rows,cached,digest = reg.panel("check")
    require(digest==PANEL, "Changed registered panel")
    code = {k:checksum(Path(k)) for k in ("scripts/map_arbitration.py","qwen_rs/land_vote.py",
        "scripts/registered_panel.py","scripts/land_detail_audit.py","scripts/sam_panel.py",
        "scripts/extension_scores.py","qwen_rs/experts.py","qwen_rs/landcover.py")}
    plan = dict(registered=PANEL,fusion=FUSION,val=SAT_SHA,train=DIGEST,n=1000,unique=500,groups=79,
                modes=list(MODES),contrasts=[list(p) for p in PAIRS],threshold=.5,code=code)
    path = OUT/"plan.json"
    if create and not path.exists():
        write(path,plan)
    require(parse(path)==plan, "Arbitration plan changed")
    return rows,cached,checksum(path)


def verify(rows,cached):
    a = parse(reg.OUT/"summary.json")
    require(a["plan"]==PANEL and a["val"]==SAT_SHA and a["n"]==1000 and a["unique"]==500
            and a["groups"]==79 and checksum(reg.OUT/"index.json")==a["index"] and
            reg.checked(rows,cached,PANEL)==parse(reg.OUT/"index.json"), "Incomplete Qwen or SAM results")
    b = parse(ROOT/"land-fusion-audit.json")
    require(b["scores"]==checksum(fusion.OUT/"scores.json") and b["train"]==DIGEST and
            b["val"]==SAT_SHA and b["n"]==1000 and b["groups"]==79 and b["unique"]==500 and
            b["weights"]==checksum(fusion.OUT/"epoch.pt"), "No verified feature comparison")
    read,controls = checked(fusion,fusion.Fusion,fusion.STEPS,FUSION)
    return read,dict(controls,base=a["rows"]["base"],sam=a["rows"]["sam"]),a["routed"]


def compare(rows,read,controls,routed):
    groups = {g:str(i) for i,g in enumerate(sorted({r["group"] for r in rows}))}
    tiles = defaultdict(list)
    for j,row in enumerate(rows):
        tiles[key(row)].append(j)
    require(len(groups)==79 and len(tiles)==500 and all(len(ids)==2 for ids in tiles.values()),
            "Missing tile or prompt")
    metrics = {k:defaultdict(Counter) for k in MODES}
    areas = {k:defaultdict(lambda:defaultdict(Counter)) for k in MODES}
    changes = {k:Counter() for k in MODES}
    routes = 0
    for i,(tile,ids) in enumerate(tiles.items(),1):
        guard()
        a,b = [rows[j] for j in ids]
        require(a["group"]==b["group"] and a["mask"]==b["mask"] and a["foreground"]!=b["foreground"],
                "Inconsistent paired targets")
        maps = read(tile)
        predictions = []
        for j in ids:
            z,sam,route = reg.read_prediction(j,rows[j],PANEL)
            predictions.append(decide(rows[j]["instruction"],route,z,sam,maps))
            routes += int(route=="segment")
        # Both questions are inferred independently. Reference pixels enter only after predictions.
        y = target(SAT,a)
        valid = y!=255
        for k in MODES:
            changes[k]["conflict"] += int((predictions[0][0][k]&predictions[1][0][k]&valid).sum())
        for j,(out,split) in zip(ids,predictions,strict=True):
            r = rows[j]
            label = r["foreground"]
            require(land_query(r["instruction"])==label and set(out)==set(MODES),"Wrong class or modes")
            g = y==label
            empty = not g.any()
            stats = evaluate(out,torch.from_numpy(np.where(valid,g.astype(np.int8),-1)),True)
            for k,c in stats.items():
                metrics[k][label].update(c)
                metrics[k][label].update(n=1,empty=int(empty))
                areas[k][groups[r["group"]]][LABELS[label]].update(c)
                diff = (out[k]!=out["joint"])&valid
                fixed = int((diff & (out[k]==g)).sum())
                hurt = int(diff.sum())-fixed
                require(hurt-fixed==c["fp"]+c["fn"]-stats["joint"]["fp"]-stats["joint"]["fn"],
                        "Inconsistent error attribution")
                changes[k].update(corrected=fixed,damaged=hurt,empty_fp=c["fp"] if empty else 0,
                    better=int(fixed>hurt),worse=int(fixed<hurt),equal=int(fixed==hurt),
                    split_errors=int(((out[k]!=g)&split&valid).sum()),split=int((split&valid).sum()))
        if i%50==0:
            print("Scored",2*i,flush=True)
    scores = {k:score_land(s) for k,s in metrics.items()}
    require(routes==routed and all(scores[k]==c for k,c in controls.items()) and
            all(changes[k]["conflict"]==0 for k in ("vae","qwen","joint","vote")),
            "Control mismatch or contradictory map")
    data = {k:{group:{name:[c[f] for f in FIELDS] for name,c in cats.items()}
               for group,cats in places.items()} for k,places in areas.items()}
    effects = paired_masks(data,FOCUS,names=MODES,contrasts=PAIRS)
    return dict(rows=scores,edits=changes,effects=effects,routed=routes,n=len(rows),
                unique=len(tiles),groups=len(groups))


def main(task):
    torch.set_num_threads(2)
    require(task in ("prepare","score"), "Invalid task")
    OUT.mkdir(parents=True,exist_ok=True)
    rows,cached,plan = prepare(task=="prepare")
    print("Plan",plan,flush=True)
    if task=="prepare":
        return
    path = OUT/"summary.json"
    deps = dict(plan=plan,val=SAT_SHA,registered=checksum(reg.OUT/"summary.json"),
                fusion=checksum(fusion.OUT/"scores.json"),audit=checksum(ROOT/"land-fusion-audit.json"))
    if path.exists():
        require(all(parse(path)[k]==v for k,v in deps.items()), "Different report")
        return
    result = compare(rows,*verify(rows,cached))
    guard()
    write(path,dict(**deps,**result))
    print("Verified",checksum(path),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
