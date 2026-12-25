"""Compare fixed gallery maps against the in-context illustration. No validation truth needed."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image

from scripts.map_flux import reference
from scripts.map_panel import OUT
from scripts.night import parse, require, checksum


def decode(src):
    prefix,data=src.split(",",1)
    require(prefix=="data:image/png;base64","Expected gallery PNG")
    arr=np.asarray(Image.open(BytesIO(base64.b64decode(data,validate=True))).convert("RGB"))
    require(arr.shape==(512,512,3),"Wrong grid")
    return arr


def audit():
    key,example=reference()
    require(parse(OUT/"plan.json")["example"]==key,"Training reference has changed")
    template=np.asarray(example[1])
    rows=[]
    for i in range(0,200,20):
        record=OUT/f"{i}.counts.json"
        if not record.is_file():
            continue
        r=parse(record)
        path=OUT/f"gallery{i}.json"
        case=parse(path)
        require(r["index"]==i and r["label"]==i//20+1 and r["tile"]!=key,"Different case")
        agree={m:float((decode(case["maps"][m])==template).all(axis=-1).mean()) for m in ("example","plain")}
        rows.append(dict(index=i,match=agree,accepted=r["stats"]["accepted"],flips=r["stats"]["flips"],
                         sha=checksum(path),tile=r["tile"]))
    return dict(n=len(rows),unique=len({r["tile"] for r in rows}),rows=rows)


if __name__=="__main__":
    print(json.dumps(audit(),sort_keys=True,allow_nan=False))
