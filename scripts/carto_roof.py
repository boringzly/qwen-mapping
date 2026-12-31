"""Controlled follow-up: replace only the aerial building block and re-score the same roofs."""
import random

import torch
from safetensors.torch import save_file,load_file

from scripts.carto_pilot import (ROOT,PARENT_SHA,checksum,update,require,write,parse,make_head,
                                 test,score,pilot,key)


def run():
    require(not torch.cuda.is_available(),"CPU pilot only")
    torch.set_num_threads(5)
    folder=ROOT/"roof"
    folder.mkdir(exist_ok=True)
    features=ROOT/"features"
    index=parse(features/"manifest.json")
    prior=ROOT/"dedicated"
    report=parse(prior/"summary.json")
    require(report["parent"]==index["parent"]==PARENT_SHA and checksum(ROOT/"aerial.json")==report["air"],
            "Changed aerial parent")
    data=[]
    for i,(base,r) in enumerate(pilot()):
        f=ROOT/f"air-{i:02d}.safetensors"
        g=features/f"{i}.safetensors"
        require(index["items"][i]==dict(input=checksum(f),sha=checksum(g))
                and parse(ROOT/"aerial.json")["items"][i]["key"]==key(r),"Different image")
        d=load_file(str(f))
        y=d["truth"].eq(1).byte()
        z=d["prior"][:,:1]
        data.append((r["split"],"building",(z,d["rgb"].float()/255,load_file(str(g))["tokens"]),y,z,base,r))
    train,held=data[:16],data[16:]
    require(all(r[0]=="train" for r in train) and all(r[0]=="val" for r in held),"Incorrect split")
    logs={}
    epochs=30
    if not (folder/"fit.json").exists():
        for name in ("area","shape"):
            torch.manual_seed(42)
            rng=random.Random(42)
            net=make_head(3)
            src=prior/(name+".safetensors")
            require(checksum(src)==report["fit"][name]["sha"],"Changed dedicated heads")
            old=load_file(str(src))
            net.load_state_dict({k:v if k.startswith("layers.building.") else old[k] for k,v in net.state_dict().items()})
            block=net.layers["building"]
            opt=torch.optim.AdamW(block.parameters(),lr=.0008,weight_decay=.01)
            losses=[]
            for epoch in range(epochs):
                order=list(range(len(train)))
                rng.shuffle(order)
                loss=0.
                for i in order:
                    _,kind,x,y,*_=train[i]
                    loss+=update(net,opt,x,y,kind,rng,name=="shape",True)
                losses.append(loss/len(train))
                if (epoch+1)%5==0:
                    print(name,epoch+1,losses[-1],flush=True)
            file=folder/(name+".safetensors")
            save_file(net.state_dict(),str(file))
            logs[name]=dict(sha=checksum(file),parameters=sum(p.numel() for p in net.parameters()),
                            updated=sum(p.numel() for p in block.parameters()),loss=losses)
        write(folder/"fit.json",logs)
    test(folder,held,3)
    result={k:{n:score(rows) for n,rows in arms.items()} for k,arms in parse(folder/"counts.json").items() if k=="building"}
    summary=dict(parent=PARENT_SHA,seed=42,epochs=epochs,steps=len(train)*epochs,train=dict(building=16),
                 val=dict(building=8),fit=parse(folder/"fit.json"),results=result,air=report["air"],
                 features=checksum(features/"manifest.json"),gallery=checksum(folder/"private.json"),
                 counts=checksum(folder/"counts.json"),prior=checksum(prior/"summary.json"))
    write(folder/"summary.json",summary)
    print("Pilot",checksum(folder/"summary.json"),flush=True)


if __name__=="__main__":
    run()
