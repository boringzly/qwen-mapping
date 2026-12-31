"""Optional training-only objectives. Labels never enter the inference path."""
import torch
import torch.nn.functional as F

STUDIES=("major","tiny","border","quiet","roads","balanced","change_edge","joint")


def mean(value,mask):
    return (value*mask).sum()/mask.sum().clamp_min(1)


def class_balance(p,y,valid):
    # Per-present-class overlap for cropland through greenhouses (ids 1..7).
    target=(y[:,None]==torch.arange(1,8,device=y.device)[None,:,None,None])&valid[:,None]
    prob=p[:,1:8]*valid[:,None]
    area=target.sum((2,3))
    overlap=(2*(target*prob).sum((2,3))+1)/(prob.sum((2,3))+area+1)
    return mean(1-overlap,area>0)


def strips(ce,y,valid):
    # Two-pixel transitions. Ignore the image exterior and changes touching NoData.
    edge=torch.zeros_like(valid)
    for i in (1,2):
        u,v=[y.narrow(i,start,y.size(i)-1) for start in (0,1)]
        neighbor=[valid.narrow(i,start,y.size(i)-1) for start in (0,1)]
        cuts=(u!=v)&neighbor[0]&neighbor[1]
        for start in (0,1):
            edge.narrow(i,start,y.size(i)-1).logical_or_(cuts)
    band=F.max_pool2d(edge.float(),3,1,1).bool()&valid
    return mean(ce,band)


def road_width(p,y,valid):
    # The central path must be covered without filling adjacent off-road pixels.
    road=(y==6)&valid
    pos=road.float()[:,None]
    weight=p[:,6:7]*valid[:,None]
    thin=pos
    center=torch.zeros_like(pos)
    for _ in range(5):
        eroded=-F.max_pool2d(-thin,3,1,1)
        center=torch.maximum(center,thin-F.max_pool2d(eroded,3,1,1))
        thin=eroded
    outer=(F.max_pool2d(pos,7,1,3)-pos)*valid[:,None]
    return mean(1-weight,center)+mean(weight,outer)


def changes(p,y,valid,recall,reject):
    # A 32-pixel cell contributes one vote, independent of the size of the whole scene.
    def tiles(x):
        return F.avg_pool2d(x.float(),32,32,ceil_mode=True,count_include_pad=False)
    true=((y==1)&valid).float()
    prob=p[:,1]*valid
    loss=prob.sum()*0.
    if recall:
        t=tiles(true)
        dice=(2*tiles(true*prob)+1.e-4)/(tiles(prob)+t+1.e-4)
        loss=loss+mean(1-dice,(t>0)&(t<=.25))
    if reject:
        # Hard negative blocks are separated from labelled changes by a buffer.
        near=F.max_pool2d(true,9,1,4)
        outside=tiles(near+~valid)==0
        peak=F.max_pool2d(prob,32,32,ceil_mode=True)
        scores=(.7*tiles(prob)+.3*peak)*outside
        top=scores.flatten().topk(min(16,scores.numel())).values
        loss=loss+top.square().mean()
    return loss


def additional(mode,p,y,valid,ce):
    if mode not in STUDIES:
        raise ValueError("Unknown map objective")
    out=p.new_zeros(())
    joint=mode=="joint"
    if p.shape[1]==11:
        if joint or mode=="major":
            out=out+.35*class_balance(p,y,valid)
        if joint or mode=="border":
            out=out+.23*strips(ce,y,valid)
        if joint or mode=="roads":
            out=out+.18*road_width(p,y,valid)
    elif p.shape[1]==2:
        if joint or mode in ("tiny","quiet","balanced"):
            out=out+.30*changes(p,y,valid,mode!="quiet",mode!="tiny")
        if joint or mode=="change_edge":
            out=out+.20*strips(ce,y,valid)
    else:
        raise ValueError("Unsupported class count")
    return out
