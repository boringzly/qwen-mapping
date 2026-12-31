"""Freeze the satellite encoder already inside the 4B adapter. Training RGB only, no extra weights."""
import torch
from safetensors.torch import load_file,save_file

from qwen_rs.runtime import open_checkpoint
from scripts.carto_pilot import ROOT,parse,checksum,require,PARENT,PARENT_SHA,write


@torch.no_grad()
def extract():
    require(not torch.cuda.is_available() and checksum(PARENT/"rs.safetensors")==PARENT_SHA,"Wrong parent")
    folder=ROOT/"features"
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    model,_=open_checkpoint(PARENT,torch.device("cpu"))
    torch.set_num_threads(12)
    scene=model.evidence_decoder.scene_time
    records=[]
    for i,info in enumerate(parse(ROOT/"aerial.json")["items"]):
        f=ROOT/f"air-{i:02d}.safetensors"
        require(checksum(f)==info["sha"],"RGB changed")
        native=load_file(str(f))["rgb"]
        z=scene.observe(native)
        require(z.shape==(1,1024,32,32) and z.isfinite().all(),"Unexpected satellite grid")
        file=folder/f"{i}.safetensors"
        save_file({"tokens":z.contiguous()},str(file))
        records.append(dict(input=info["sha"],sha=checksum(file)))
        print(i,flush=True)
    write(folder/"manifest.json",dict(parent=PARENT_SHA,items=records))


if __name__=="__main__":
    extract()
