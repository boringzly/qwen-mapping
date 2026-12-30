"""Trainable interaction between the Qwen land map and embedded RGB experts."""
import torch
from torch import nn
from torch.nn import functional as F

from .evidence import conv
from .joint import land_loss
from .native import contour_loss, resize
from .proposals import local_mask_loss, hard_negative_loss


def residual(cin):
    head = nn.Conv2d(cin,4,1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def peak(x,k):
    return F.max_pool2d(x,k,k,ceil_mode=True)


def proposal_loss(logits,target):
    """Preserve one-pixel positives and skip unlabelled negative cells."""
    t = target.to(logits.device)
    z = logits.float()
    pos = peak((t>0).float(),8).bool()
    neg = ~pos & ~peak((t<0).float(),8).bool()
    if z.shape!=pos.shape:
        raise ValueError("Candidate grid must be native stride 8")
    def focal(x,take):
        loss = F.softplus(-x)*(-x).sigmoid().square()
        return (loss*take).sum()/take.sum().clamp_min(1)
    return focal(z,pos)+focal(-z,neg)


class MapRefiner(nn.Module):
    """Preserve the mode-2 response at initialization. No label or class ID at inference."""
    def __init__(self,width,mode=3):
        super().__init__()
        if mode not in (3,4,5):
            raise ValueError("Expected both, map only or proposal only")
        self.mode = mode
        self.map_mix = nn.Sequential(conv(128+33,48,1),conv(48,32),nn.Conv2d(32,22,1))
        self.readout = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,11))
        self.boundary = nn.Sequential(conv(32+11+3,24),nn.Conv2d(24,4,1))
        self.land = nn.Sequential(conv(32+11+4,24),residual(24))
        self.search = nn.Sequential(conv(107+32,48,1),conv(48,32))
        self.objectness = nn.Sequential(conv(64,32),nn.Conv2d(32,1,1))
        self.refine = nn.Sequential(conv(32+32+2,24),conv(24,16),residual(16))
        # Build in identical order before dropping the inactive path. This keeps
        # both initial tensors and the RNG state aligned with the combined run.
        if mode==4:
            del self.search,self.objectness,self.refine
        if mode==5:
            del self.map_mix,self.readout,self.boundary,self.land

    def forward(self,task,mask,native,clues,text,classes):
        if (self.mode==4 and task=="change") or (self.mode==5 and task=="segment"):
            return mask,None
        h,w = mask.shape[-2:]
        size = native.shape[-2:]
        prior = peak(mask.detach().float().sigmoid(),2)
        def full(z):
            return F.pixel_shuffle(z,2)[...,:h,:w]
        if task=="segment":
            # One common map per scene, separate language queries for each mask.
            p = clues[:,-11:].float()
            q = resize(classes.float(),p.shape[-2:]).softmax(1)
            mix = torch.cat((clues,q,(p-q).abs()),1)
            gate,delta = self.map_mix(mix).float().chunk(2,dim=1)
            logits = torch.lerp(q.clamp_min(1e-5).log(),p.clamp_min(1e-5).log(),gate.sigmoid())+delta
            prob = resize(logits.softmax(1),size).expand(len(text),-1,-1,-1)
            query = self.readout(text).float().softmax(1)[:,:,None,None]
            selected = (prob*query).sum(1,keepdim=True)
            border = F.max_pool2d(selected,3,1,1)+F.max_pool2d(-selected,3,1,1)
            z = torch.cat((native,prob,selected,border,prior),1)
            edges = self.boundary(z)
            shift = self.land(torch.cat((z,edges.sigmoid().mean(1,keepdim=True)),1))
            return mask+full(shift),dict(map_logits=logits,edge=full(edges))
        # Predict candidates independently of the final threshold. A cell can fire even
        # when the parent predicted no mask. Hard negatives supervise the final mask.
        y = self.search(torch.cat((clues,resize(native,clues.shape[-2:])),1))
        score = self.objectness(torch.cat((peak(y,2),F.avg_pool2d(y,2,2,ceil_mode=True)),1))
        gate = F.interpolate(score.sigmoid(),scale_factor=4,mode="bilinear",align_corners=False)
        gate = gate[...,:size[0],:size[1]]
        local = torch.cat((native,resize(y,size),prior,gate),1)
        shift = self.refine(local)*gate
        return mask+full(shift),dict(regions=score)


def refine_loss(pred,inputs):
    aux = pred["refinement"]
    t = inputs["target"]
    if "video" in aux:
        from .scene_time import video_loss
        return video_loss(pred,t)
    if "rescue" in aux:
        from .geo import rescue_loss
        return rescue_loss(aux,t)
    if "regions" in aux:
        z = pred["output"]
        return (.25*proposal_loss(aux["regions"],t)+.20*local_mask_loss(z,t)
                +.06*hard_negative_loss(z,t))
    z = aux["edge"]
    term = .10*contour_loss(z[:1].float(),t.to(z.device))
    if "paired_target" in inputs:
        term = term+.10*contour_loss(z[1:].float(),inputs["paired_target"].to(z.device))
    if "land_target" in inputs:
        term = term+.25*land_loss(aux["map_logits"],inputs["land_target"])
    if "selector" in aux and "class_targets" in inputs:
        term = term+.15*F.cross_entropy(aux["selector"],inputs["class_targets"].to(z.device))
    return term
