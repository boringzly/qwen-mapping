"""Reproduce the fixed ten local vote examples from verified registered predictions."""
import numpy as np
import torch

from qwen_rs.land_vote import decide
from scripts import land_fusion as study, registered_panel as panel
from scripts.aligned_gallery import errors
from scripts.fusion_predict import PLAN, select
from scripts.land_detail_audit import checked
from scripts.map_arbitration import PANEL
from scripts.map_data import ROOT, SAT, key, paint, rgb, target, write
from scripts.night import checksum, parse, require
from scripts.sam_panel import url

AUDIT = "ecaf2a619e519b139619b4656d0a42de631ef4bfab84b0b2c5a8f4aff960df58"


def run():
    torch.set_num_threads(2)
    ref = ROOT/"arbitration/summary.json"
    path = ROOT/"private-land-vote.json"
    require(checksum(ref)==AUDIT and parse(ref)["fusion"]==checksum(study.OUT/"scores.json")
            and parse(ref)["registered"]==checksum(panel.OUT/"summary.json"),"Unverified comparison")
    rows,_,digest = panel.panel("check")
    index = parse(panel.OUT/"index.json")
    require(digest==PANEL and parse(panel.OUT/"summary.json")["index"]==checksum(panel.OUT/"index.json"),
            "Changed prompt references")
    lookup = {(key(r),r["instruction"]):j for j,r in enumerate(rows)}
    read,_ = checked(study,study.Fusion,study.STEPS,PLAN)
    base = ROOT/"flux"
    source = base/"gallery.json"
    require(checksum(source)==parse(base/"summary.json")["gallery"],"Changed source")
    items = []
    for j,c in enumerate(parse(source)):
        tile = parse(base/f"{20*j}.counts.json")["tile"]
        i = lookup[tile,c["prompt"]]
        r = rows[i]
        require(checksum(panel.artifact(i))==index[str(i)],"Changed registered prediction")
        z,sam,route = panel.read_prediction(i,r,digest)
        maps = read(tile)
        masks,split = decide(c["prompt"],route,z,sam,maps)
        code = select(maps,"vote")
        label = r["foreground"]
        require(label==j+1 and route=="segment" and np.array_equal(code==label,masks["vote"]),
                "Different inference rule")
        y = target(SAT,r)
        valid = y!=255
        g = y==label
        require(c["image"]==url(rgb(SAT,r)[0]) and c["truth"]==url(g) and c["label"]==url(paint(y))
                and c["masks"]["base"]==url((z>=0)&valid),"Different task or baseline")
        all_split = (maps["vae"]!=maps["qwen"])|(maps["vae"]!=maps["joint"])
        items.append(dict(prompt=c["prompt"],map=url(paint(code)),mask=url((code==label)&valid),
                          errors=errors(code==label,g,valid),disagreement=url(all_split),
                          disputed=int(split.sum()),valid=int(valid.sum())))
    require(len(items)==10,"Incomplete vote gallery")
    data = dict(audit=AUDIT,gallery=checksum(source),items=items)
    if not path.exists():
        write(path,data)
    require(parse(path)==data,"Different gallery")
    print("Verified",checksum(path))


if __name__=="__main__":
    run()
