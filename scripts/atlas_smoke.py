"""Exercise a real 4B warm start and gradients on training rows only. Never write weights."""
import sys
import torch
from dataclasses import asdict

from qwen_rs.backbone import Tuning
from qwen_rs.data import Instructions, model_inputs
from qwen_rs.joint import land_loss, support_loss
from qwen_rs.mask_training import augment
from qwen_rs.model import Interpreter
from qwen_rs.proposals import hard_negative_loss, local_mask_loss, proposal_loss
from qwen_rs.native import contour_loss
from qwen_rs.runtime import build, warm_start
from scripts.night import checksum, parse, require
from scripts.zoom import PARENT, SHA, data


def smoke(detail=False, cuda=False, rescue=False, cascade=False, query=False):
    torch.set_num_threads(16)
    torch.manual_seed(42)
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        require(torch.cuda.device_count()==1, "Expose one idle GPU")
    ref = parse(PARENT/"rs.json")
    require(checksum(PARENT/"rs.safetensors")==SHA and not ref["smoke"],"Expected verified 4B parent")
    parts = (("prompt_edge","hires_decoder","pair_align","change_decoder") if detail else
             ("land_aux","edge_decoder","change_decoder"))
    if rescue:
        parts = ("change_decoder", "change_proposal")
    if cascade:
        if rescue or detail:
            raise ValueError("Select one study")
        parts = ("region_decoder", "change_decoder", "change_cascade", "change_verifier")
    if query:
        if rescue or detail or cascade:
            raise ValueError("Choose one study")
        parts = ("change_decoder", "query_decoder", "semantic_bridge", "mask_flow")
    tuning = Tuning(**ref["tuning"], **dict.fromkeys(parts,True))
    ds = Instructions(data("fresh")[0],"train",768,True)
    require(ds.pair_queries(42,4)==3532 and ds.enable_land()==3400,"Unexpected train units")
    chosen = {}
    for i,unit in enumerate(ds.units):
        row,task,*_ = ds.items[unit[0]]
        if task=="segment" and row.get("dataset")=="land-cover-v2" and len(unit)==2:
            chosen.setdefault(task,i)
        elif task=="change" and task not in chosen:
            sample = ds[i]
            if 0 < (sample["target"]>0).sum()*100 <= sample["target"].numel():
                chosen[task]=i
        if len(chosen)==2:
            break
    require(len(chosen)==2,"Missing paired satellite or small positive")
    print("Loading real Qwen3-VL-4B",flush=True)
    net = build(ref["model"],tuning,device)
    warm_start(net,PARENT,dict(ref,tuning=asdict(tuning)))
    print("Branch parameters",{k:sum(p.numel() for p in getattr(net,k).parameters()) for k in parts},
          "trainable",sum(p.numel() for p in net.parameters() if p.requires_grad),flush=True)
    net.train()
    for task in (("change",) if rescue else ("segment","change")):
        net.zero_grad(set_to_none=True)
        s = augment(ds[chosen[task]],dict(land_d4=True,date_jitter=True,seed=42))
        print("Forward",task,s["size"],flush=True)
        pred = net(**model_inputs(s,device),prompt=s["prompt"],supervise=task,
                   paired_prompt=s.get("paired_prompt"),joint_land=task=="segment" and not (detail or cascade))
        loss = sum(Interpreter.losses(pred,s["target"],s["size"]))
        if query:
            from qwen_rs.query import direct_loss
            check = parts
            target = s["target"]
            if task == "segment":
                check = parts[1:]
                target = torch.cat((target,s["paired_target"]))
                loss = loss+sum(Interpreter.losses(pred["paired"],s["paired_target"],s["size"]))
                loss = loss+.2*land_loss(pred["land_logits"],s["land_target"])
            else:
                loss = loss+.08*support_loss(pred["support"],target)
            loss = loss+.25*direct_loss(pred["direct"],target,2 if task=="segment" else 8)
            loss = loss+.15*net.mask_flow.loss(pred["flow_condition"],pred["flow_input"],target)
        elif task=="segment":
            loss = loss+sum(Interpreter.losses(pred["paired"],s["paired_target"],s["size"]))
            aux = 0 if detail or cascade else land_loss(pred["land_logits"],s["land_target"])
            edge = pred["edge_logits"]
            boundary = contour_loss(edge[:1],s["target"].to(device))+contour_loss(edge[1:],s["paired_target"].to(device))
            loss = loss+.2*aux+(.05 if detail or cascade else .1)*boundary
            check = parts[:1] if cascade else parts[:2]
        else:
            loss = loss+.08*support_loss(pred["support"],s["target"])
            check = parts[1:] if detail else parts[2:]
            if cascade:
                from qwen_rs.cascade import cascade_loss, verifier_loss
                check = parts[1:]
                local = cascade_loss(pred["coarse"],pred["candidate"],s["target"])
                verify = verifier_loss(pred["rejection"],pred["candidate"],s["target"])
                require(local > 0 and verify > 0, "Inactive cascade")
                loss = loss+.12*local+.08*verify
            if rescue:
                from scripts.rescue import WEIGHTS
                check = parts
                for key, fn, field in (("change_proposal", proposal_loss, "proposals"),
                                       ("local_mask", local_mask_loss, "output"),
                                       ("hard_negative", hard_negative_loss, "output")):
                    term = fn(pred[field], s["target"])
                    require(torch.isfinite(term) and term > 0, "Inactive " + key)
                    print(key, round(term.item(), 6), flush=True)
                    loss = loss + WEIGHTS[key] * term
        require(torch.isfinite(loss),"Nonfinite smoke loss")
        print("Backward",task,round(loss.item(),5),flush=True)
        loss.backward()
        require(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None),"Nonfinite gradient")
        for name in check:
            require(any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(net,name).parameters()),
                    "No gradient for "+name)
        require(any(p.grad is not None and p.grad.abs().sum()>0 for p in net.backbone.net.visual.parameters()),
                "Frozen visual path")
        print(task,"verified", "peak MiB",torch.cuda.max_memory_allocated()//2**20 if cuda else None,flush=True)
        del pred,loss
    print("4B smoke passed",flush=True)


if __name__=="__main__":
    smoke("--detail" in sys.argv, "--cuda" in sys.argv, "--rescue" in sys.argv, "--cascade" in sys.argv,
          "--query" in sys.argv)
