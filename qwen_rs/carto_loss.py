"""Supervision from checked annotations. All vectors use pixel centres, not polygon corners."""
import torch
from torch.nn import functional as F
from .cartography import LINE,context
from .diagnostics import boundaries


def axis(z):
    smooth=context(z,5)
    padded=F.pad(smooth,(1,1,1,1),mode="replicate")
    gx=padded[:,:,1:-1,2:]-padded[:,:,1:-1,:-2]
    gy=padded[:,:,2:,1:-1]-padded[:,:,:-2,1:-1]
    tensor=context(torch.cat((gx.square()-gy.square(),2*gx*gy),1),9)
    return F.normalize(tensor,dim=1,eps=1e-4)


def vector_targets(line):
    """Estimate a chord of each annotated local line by two farthest-point sweeps."""
    h,w=line.shape
    m=F.pad(line,(0,-w%LINE,0,-h%LINE))
    cells=F.pixel_unshuffle(m[None,None].float(),LINE)[0].permute(1,2,0).bool()
    axis=torch.arange(LINE,device=line.device,dtype=torch.float32)
    coords=torch.stack(torch.meshgrid(axis,axis,indexing="ij"),-1).flatten(0,1).flip(1)
    def far(p):
        dist=(coords-p.unsqueeze(-2)).square().sum(-1)
        return coords[dist.masked_fill(~cells,-1.).argmax(-1)]
    a=far(coords[cells.float().argmax(-1)])
    b=far(a)
    valid=(cells.sum(-1)>=2)&((a-b).square().sum(-1)>=2)
    return valid,torch.stack((a,b),-2)/(LINE-1)


def chord_loss(raw,line,valid,boost=2):
    take,xy=vector_targets(line)
    h,w=valid.shape
    bad=F.max_pool2d((~valid).float()[None,None],LINE,LINE,ceil_mode=True)[0,0].bool()
    score=raw[0,0]
    where=raw[0,1:].permute(1,2,0).reshape(*score.shape,2,2).sigmoid()
    positive=take&~bad
    cls=F.binary_cross_entropy_with_logits(score,take.float(),reduction="none")
    # Modest upweighting for sparse target cells. Singleton annotations have no usable chord.
    weight=(~bad).float()*(1+boost*take)
    cls=(weight*cls).sum()/weight.sum().clamp_min(1)
    def error(y):
        return F.smooth_l1_loss(where,y,beta=.15,reduction="none").mean((-2,-1))
    distance=torch.minimum(error(xy),error(xy.flip(-2)))
    return cls+2*(distance*positive).sum()/positive.sum().clamp_min(1)


def soft_skeleton(p):
    m=F.avg_pool2d(p,2,2,ceil_mode=True)
    result=torch.zeros_like(m)
    for _ in range(7):
        erosion=-F.max_pool2d(-m,3,1,1)
        fine=(m-F.max_pool2d(erosion,3,1,1)).relu()
        result=result+(1-result)*fine
        m=erosion
    return result


def objective(output,target,kind,geometric,tuned=False,roof=False):
    logit,raw=output
    z=logit.float()
    valid=target!=255
    gold=(target==1)
    y=gold[None,None].float()
    mask=valid[None,None].float()
    p=z.sigmoid()*mask
    loss=F.binary_cross_entropy_with_logits(z,y,reduction="none")
    def avg(value,where):
        return (value*where).sum()/where.sum().clamp_min(1)
    if tuned and kind=='building':
        loss=loss*(1+2*y)
    area=avg(loss,mask)+.45*(1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1))
    if not geometric:
        return area
    edge=boundaries(gold,valid)
    band=F.max_pool2d(edge[None,None].float(),5,1,2)*mask
    line=edge
    if kind in ("land","road"):
        from scripts.raster_geometry import skeleton
        line=skeleton(gold).to(z.device)
        mid=line[None,None].float()
        thin=soft_skeleton(p)
        truth=F.max_pool2d(y,2,2,ceil_mode=True)
        precision=(1+(thin*truth).sum())/(1+thin.sum())
        recall=(1+(p*mid).sum())/(1+mid.sum())
        union=1-2*precision*recall/(precision+recall)
        structure=.23*union+.16*avg(F.softplus(-z),mid)
    elif kind=="building":
        # Double-angle structure tensor ignores normal sign and respects oblique roofs.
        ref=axis(y)
        direction=1-(axis(p)*ref).sum(1,keepdim=True)
        space=(F.max_pool2d(y,7,1,3)-y)*mask
        structure=.18*avg(direction,band)+.10*avg(p.square(),space)
    else:
        # Signed strips on both sides prevent a soft, displaced boundary from scoring well.
        inner=band*y
        outer=band*(1-y)
        structure=.18*(avg((1-p).square(),inner)+avg(p.square(),outer))
    if tuned:
        return area+.12*avg(loss,band)+.45*structure+.11*chord_loss(raw,line,valid,6 if roof else 2)
    return area+.10*avg(loss,band)+structure+.18*chord_loss(raw,line,valid)
