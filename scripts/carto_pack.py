"""Build a self-contained cartographic increment on top of a pinned Qwen mapping adapter."""
from pathlib import Path
from tempfile import mkdtemp

import torch
from safetensors.torch import load_file,save_file

from qwen_rs.cartography import make_head
from scripts.map_data import checksum,require,write
from scripts.night import parse


def bundle(parent,sha,weights,model_sha,folder,study,version=1):
    require(checksum(parent/"rs.safetensors")==sha and checksum(weights)==model_sha,"Changed model")
    meta=parse(parent/"rs.json")
    require("cartography" not in meta and meta["tuning"]["label_head"] in ("categorical","onepass"),
            "Already augmented, or incompatible parent")
    old=load_file(str(parent/"rs.safetensors"))
    net=make_head(version)
    net.load_state_dict(load_file(str(weights)),strict=True)
    additional=net.state_dict(prefix="cartography.")
    require(not set(old)&set(additional) and all(t.isfinite().all() for t in additional.values()),"Bad geometry head")
    if not folder.exists():
        folder.parent.mkdir(parents=True,exist_ok=True)
        tmp=Path(mkdtemp(dir=folder.parent,prefix="carto-staging-"))
        save_file(old|additional,str(tmp/"rs.safetensors"))
        fields={k:meta[k] for k in ("version","tasks","model","size","smoke","tuning","spec")}
        fields["cartography"]=dict(version=version,study=study,parent=sha,branch=model_sha,inference_only=True)
        write(tmp/"rs.json",fields)
        tmp.rename(folder)
    info=parse(folder/"rs.json")["cartography"]
    require(info==dict(version=version,study=study,parent=sha,branch=model_sha,inference_only=True),"Different settings")
    current=load_file(str(folder/"rs.safetensors"))
    require(current.keys()==set(old)|set(additional) and all(torch.equal(current[k],v) for k,v in (old|additional).items()),
            "Mismatched joint tensors")
    return checksum(folder/"rs.safetensors")


if __name__=="__main__":
    from scripts.carto_pilot import ROOT,PARENT,PARENT_SHA
    torch.set_num_threads(2)
    import sys
    v=3 if "--roof" in sys.argv else 2 if "--dedicated" in sys.argv else 1
    trial=ROOT/("roof" if v==3 else "dedicated" if v==2 else "trial")
    s=parse(trial/"summary.json")
    require(s["parent"]==PARENT_SHA and s["gallery"]==checksum(trial/"private.json")
            and s["counts"]==checksum(trial/"counts.json"),"Unverified pilot")
    print(bundle(PARENT,PARENT_SHA,trial/"shape.safetensors",s["fit"]["shape"]["sha"],trial/"final","pilot",v))
