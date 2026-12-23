"""Private, fixed-order, same-weight previews. Never write samples into public summaries."""
import json

import torch

from qwen_rs.data import Instructions,model_inputs
from qwen_rs.decoder_probe import SEG,CD,VERSION,variants
from qwen_rs.model import decode
from qwen_rs.runtime import open_checkpoint
from scripts.extension_eval import DATA, audit, choose_change, jpeg, mask_uri
from scripts.night import EVAL, atomic, check_val, checksum, read, require
from scripts.zoom import PARENT, SHA, ROOT


def select():
    sat = DATA/"satellite"
    check_val(sat,audit()["validation"]["satellite"])
    ds = Instructions(sat,"val",768,True)
    for category in ("耕地","水域","居民地","道路"):
        for i,(row,*_) in enumerate(ds.items):
            if row["query"]==category:
                sample = ds[i]
                if (sample["target"]>0).any():
                    yield category,sample
                    break
        else:
            raise ValueError("No positive for "+category)
    data,digest,n = EVAL["change"]
    check_val(data,digest)
    ds = Instructions(data,"val",768,True)
    rows = list(read(PARENT.parent/"change"/"review.jsonl"))
    locations = {r["id"]:i for i,(r,*_) in enumerate(ds.items)}
    require(len(locations)==len(rows)==n,"Different validation set")
    for i,title in choose_change(rows):
        if title in ("极小变化 1","小变化 1","较大变化 1","空标注 1"):
            yield title,ds[locations[rows[i]["id"]]]


def main():
    dest = ROOT/"private-decoder.json"
    require(not dest.exists() and checksum(PARENT/"rs.safetensors")==SHA,"Existing cache or changed model")
    torch.set_num_threads(16)
    device = torch.device("cpu")
    selected = list(select())
    require(len(selected)==8,"Unexpected example count")
    net,meta = open_checkpoint(PARENT,device)
    require(not meta["smoke"] and meta["size"]==768,"Unexpected model")
    cases = []
    for name,s in selected:
        print("Evaluating",name,flush=True)
        with torch.no_grad():
            pred = net(**model_inputs(s,device),prompt=s["prompt"])
        gold,valid = s["target"][0,0]>0,s["target"][0,0]>=0
        item = dict(name="掩膜对照 · "+name,task=s["task"],size=s["size"],prompt=s["prompt"],
                    image=jpeg(s["native"][-1]),truth=mask_uri(gold.numpy()*255),decoder=True)
        if not valid.all():
            item["valid"] = mask_uri(valid.numpy()*255)
        if s["task"]=="change":
            item["earlier"] = jpeg(s["native"][0])
        keys = SEG if s["task"]=="segment" else CD
        if pred["task"]==s["task"]:
            views=variants(pred,s["size"],s["native"])
            require(torch.equal(views[0],decode(pred,s["size"])),"Mask drift")
            for key,mask in zip(keys,views,strict=True):
                item["dc_"+key] = mask_uri((mask & valid).numpy()*255)
        else:
            item.update({"dc_"+key:None for key in keys})
        print(name,pred["task"],flush=True)
        cases.append(item)
    require(len(cases)==8,"Incomplete examples")
    atomic(dest,json.dumps(dict(version=VERSION,sha=SHA,items=cases),ensure_ascii=False))
    print("Private gallery verified",checksum(dest),flush=True)


if __name__=="__main__":
    main()
