"""Three predetermined binary change examples shared with the frozen SAM panel."""
import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.map_data import ROOT, write
from scripts.night import checksum, parse, require
from scripts.sam_panel import url
from scripts.temporal_predict import WEIGHT, disagreement, load_model, proposal


PANEL = Path("runs/sam31-v1/private-sam.json")
GALLERY = "4eaa65317af96577c63fecdce6e265188beed43e59574ce809b288f15e76be7b"
OUT = ROOT/"private-change-examples.json"


def decode(src):
    prefix = "data:image/png;base64,"
    require(src.startswith(prefix),"Unknown sample encoding")
    with Image.open(BytesIO(base64.b64decode(src[len(prefix):],validate=True))) as image:
        return np.array(image)


def source():
    require(checksum(PANEL)==GALLERY and parse(PANEL.with_name("summary.json"))["gallery"]==GALLERY,
            "Wrong SAM panel")
    cases = parse(PANEL)[10:]
    require(len(cases)==3 and all(len(r["images"])==2 for r in cases),"Expected fixed change samples")
    return cases


def generate():
    torch.set_num_threads(4)
    require(not torch.cuda.is_available(),"CPU panel only")
    net = load_model()
    items = []
    for j,case in enumerate(source()):
        frames = list(map(decode,case["images"]))
        mask = proposal(net,frames)
        original = decode(case["masks"]["base"])>0
        diff = disagreement(original,mask)
        truth = decode(case["truth"])>0
        p = int(truth.sum())
        require((0 if p==0 else 1 if p*1000<=truth.size else 2)==j and 100*p<=truth.size,
                "Wrong strata")
        items.append(dict(prompt=case["prompt"],mask=url(mask),comparison=url(diff),
                     qwen_only=int((original&~mask).sum()),specialist_only=int((mask&~original).sum()),
                     overlap=int((mask&original).sum())))
    result = dict(weight=WEIGHT,gallery=GALLERY,items=items)
    if OUT.exists():
        require(parse(OUT)==result,"Panel replay differs")
    else:
        write(OUT,result)
    print("Verified change gallery",checksum(OUT),flush=True)


if __name__=="__main__":
    generate()
