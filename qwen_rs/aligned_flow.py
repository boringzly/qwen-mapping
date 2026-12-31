"""Instruction-guided rectified flow on a lossless grid of logit corrections."""
import torch
from torch import nn
from torch.nn import functional as F

from .evidence import conv
from .map_generation import pack, zero_head
from .native import resize


class SpatialBlock(nn.Module):
    """Mix a whole row and column of mask tokens without a dense HW x HW matrix."""
    def __init__(self):
        super().__init__()
        self.input = nn.GroupNorm(8,64)
        self.qkv = nn.Conv2d(64,192,1)
        self.out = nn.Conv2d(64,64,1)
        self.ff = nn.Sequential(conv(64,96,1),nn.Conv2d(96,64,1))

    def forward(self,x):
        for _ in range(2):
            b,_,h,w = x.shape
            q,k,v = self.qkv(self.input(x)).reshape(b,3,4,16,h,w).permute(1,0,4,2,5,3).unbind()
            a = F.scaled_dot_product_attention(q.reshape(b*h,4,w,16).contiguous(),
                                               k.reshape(b*h,4,w,16).contiguous(),
                                               v.reshape(b*h,4,w,16).contiguous())
            y = a.reshape(b,h,4,w,16).permute(0,2,4,1,3).reshape(b,64,h,w)
            x = (x+self.out(y)).transpose(-2,-1)
        return x+self.ff(x)


class AlignedFlow(nn.Module):
    """Both arms predict an endpoint parameterization of the same linear velocity field."""
    def __init__(self,width,mode):
        super().__init__()
        if mode not in ("flow","feedback"):
            raise ValueError("Unknown flow decoder")
        self.mode = mode
        self.text = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64))
        self.visual = nn.ModuleDict({k:conv(n,64,1) for k,n in (("segment",1024),("change",64))})
        self.align = nn.ModuleDict({k:nn.Conv2d(64,n,1) for k,n in (("segment",1024),("change",64))})
        self.fine = conv(32+16+1,32,1)
        self.state = conv(32+16+2,32)
        self.token = conv(32,64,1)
        self.update = nn.Sequential(nn.Linear(64*4,96),nn.SiLU(),nn.Linear(96,128))
        self.mix = SpatialBlock()
        self.decode = nn.Sequential(conv(32+64+1,32,1),conv(32,32),zero_head(32,16))

    def condition(self,task,z,prior,text,feature):
        # Match mask and image tokens on the same grid. Neither reference needs labels.
        if task=="segment":
            ref = feature[1].detach().float()  # DINO block 18, before the trainable tail
        elif task=="change" and len(feature)==2:
            ref = (feature[:1]-feature[1:]).detach().float().abs()
        else:
            raise ValueError("Expected single-date DINO or a pair of RGB feature maps")
        fine = F.avg_pool2d(z,2,2,ceil_mode=True)
        flag = torch.full_like(fine[:,:1],float(task=="change"))
        fine = self.fine(torch.cat((fine,prior.tanh(),flag),1))
        shape = tuple((n+3)//4 for n in fine.shape[-2:])
        ref = resize(ref,shape)
        visual = self.visual[task](ref)
        return fine,self.text(text.float()),visual,ref,task

    def endpoint(self,context,state,prior,t):
        fine,prompt,visual,_,_ = context
        stamp = torch.ones_like(fine[:,:1])*t
        detail = self.state(torch.cat((fine,state,stamp,1-stamp),1))
        # Only feedback uses the evolving mask to refresh foreground/background/edge
        # evidence. The control still receives the same noisy state and time in detail.
        guess = prior + 4*t*state if self.mode=="feedback" else prior
        p = guess.sigmoid().mean(1,keepdim=True)
        band = 4*p*(1-p)
        weights = resize(torch.cat((p,1-p,band),1),visual.shape[-2:]).flatten(2)
        weights = weights/(weights.sum(-1,keepdim=True)+1.)
        regions = (weights @ visual.flatten(2).transpose(1,2)).flatten(1)
        gain,bias = self.update(torch.cat((prompt,regions),1)).chunk(2,1)
        tokens = self.token(F.avg_pool2d(detail,4,4,ceil_mode=True)) + visual
        tokens = self.mix(tokens*(1+gain.tanh()[:,:,None,None])+bias[:,:,None,None])
        y = torch.cat((detail,resize(tokens,detail.shape[-2:]),band),1)
        return self.decode(y).float(),tokens

    def forward(self,task,z,mask,aux,text,feature):
        prior = pack(mask.detach().float(),4)
        context = self.condition(task,z,prior,text,feature)
        # No random-state changes outside this sampling loop. Both prompts start identically.
        rng = torch.Generator(device=prior.device).manual_seed(314159)
        state = torch.randn(prior[:1].shape,device=prior.device,generator=rng).expand_as(prior)
        with torch.no_grad():
            for t in (0.,.25,.5):
                end,_ = self.endpoint(context,state,prior,t)
                state = state + .25*(end-state)/(1-t)
        # At t=.75 a last Euler step lands exactly on the predicted endpoint.
        end,_ = self.endpoint(context,state,prior,.75)
        h,w = mask.shape[-2:]
        delta = F.pixel_shuffle(4*end,4)[...,:h,:w]
        return mask+delta,dict(aux,label_condition=context,label_prior=prior)

    def loss(self,aux,target):
        prior = aux["label_prior"]
        context = aux["label_condition"]
        _,_,_,ref,task = context
        target = target.to(prior.device)
        valid = pack((target>=0).float(),4)
        sign = pack((target>0).float()*2-1,4)
        if sign.shape!=prior.shape:
            raise ValueError("Misaligned flow supervision")
        # Move wrong or uncertain logits toward a signed margin of three, leave
        # correct confident pixels alone. Cap extreme corrections at eight logits.
        goal = valid*sign*(3-sign*prior).clamp(0,8)/4
        t = torch.randint(4,(),device=prior.device).float()/4
        noise = torch.randn_like(prior)
        state = noise*(1-t)+goal*t
        end,tokens = self.endpoint(context,state,prior,t)
        velocity = (end-state)/(1-t)
        err = (velocity-(goal-noise)).square()
        weight = valid*(1+3*(sign>0).float())
        # Normalize the four time levels by mean inverse squared remaining time.
        flow = (err*weight).sum((1,2,3))/weight.sum((1,2,3)).clamp_min(1)
        flow = flow/((1+16/9+4+16)/4)
        keep = F.avg_pool2d(valid.mean(1,keepdim=True),4,4,ceil_mode=True)[:,0]
        match = 1-F.cosine_similarity(self.align[task](tokens).float(),ref,dim=1,eps=1e-6)
        alignment = (match*keep).sum((1,2))/keep.sum((1,2)).clamp_min(1)
        return (flow+.1*alignment).sum()
