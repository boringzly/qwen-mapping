"""Build an inference-only pilot adapter. Check two full predictions against the cached trial."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import mkdtemp
import numpy as np
from safetensors.torch import load_file,save_file
import torch

from qwen_rs.raster import RasterHead
from qwen_rs.raster_predict import generate
from qwen_rs.runtime import open_checkpoint
from scripts.raster_cache import CACHE,PARENT,PROMPT,SHA,selection
from scripts.map_data import checksum,key,require,write
from scripts.night import parse

FINAL=CACHE/"pilot-bundle"


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    require(not torch.cuda.is_available() and checksum(PARENT/"rs.safetensors")==SHA,"CPU and sealed parent required")
    verified=parse(CACHE/"verified.json")
    pilot=verified["studies"]["rollout"]
    branch=CACHE/"rollout/categorical.safetensors"
    require(pilot["parent"]==SHA and pilot["models"]["categorical"]["sha"]==checksum(branch)
            and checksum(CACHE/"manifest.json")==pilot["manifest"],"Different pilot weights")
    manifest=parse(CACHE/"manifest.json")
    head=RasterHead("categorical").eval()
    head.load_state_dict(load_file(str(branch)),strict=True)
    weights=load_file(str(PARENT/"rs.safetensors"))
    addition=head.state_dict(prefix="evidence_decoder.scene_time.generator.")
    require(not set(weights)&set(addition) and not FINAL.exists(),"Unexpected existing model")
    tmp=Path(mkdtemp(dir=CACHE,prefix="pilot-staging-"))
    folder=tmp/"final"
    folder.mkdir(parents=True)
    save_file(weights|addition,str(folder/"rs.safetensors"))
    meta=parse(PARENT/"rs.json")
    info={k:meta[k] for k in ("version","tasks","tuning","spec","model","smoke","size")}
    info["tuning"]["label_head"]="categorical"
    info["pilot"]=dict(parent=SHA,source=checksum(branch),train=24,steps=72,epochs=3,inference_only=True)
    write(folder/"rs.json",info)
    cpu=torch.device("cpu")
    del weights,addition
    net,reloaded=open_checkpoint(folder,cpu)
    import rasterio
    torch.set_num_threads(16)
    print("Loaded joint adapter",flush=True)
    items=selection()
    results=[]
    for j in (6,7):
        i=24+j
        base,row,band=items[i]
        f=CACHE/f"{i:02d}.safetensors"
        require(manifest["items"][i]["sha"]==checksum(f) and key(row)==manifest["items"][i]["key"]
                and row["split"]=="val","Changed test cases")
        raw=load_file(str(f))
        args=SimpleNamespace(out=tmp/row["task"],images=[base/p for p in row["images"]],map_steps=4,
                             prompt=PROMPT if row["task"]=="segment" else row["instruction"])
        generate(net,args,reloaded,768,cpu,{})
        with rasterio.open(args.out/"map.tif") as ds:
            output=ds.read(1)
        pred=head.sample(head.condition(raw["prior"],raw["features"],raw["rgb"]))[0][0]
        expected=pred.argmax(0) if row["task"]=="segment" else pred[1]>=pred[0]
        delta=int((expected.numpy()!=output).sum())
        print(row["task"],"mismatched",delta,flush=True)
        require(delta==0,"Raw input and cached output differ")
        results.append(dict(index=j+1,task=row["task"],different=delta,pixels=int(output.size)))
    write(tmp/"checked.json",dict(sha=checksum(folder/"rs.safetensors"),demo=results))
    tmp.rename(FINAL)
    print("Ready",parse(FINAL/"checked.json"),flush=True)


if __name__=="__main__":
    run()
