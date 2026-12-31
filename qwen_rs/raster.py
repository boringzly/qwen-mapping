"""Native class-ID maps, with a discrete conditional flow and a matched direct control."""
import torch
from torch import nn
from torch.nn import functional as F

from .evidence import conv
from .landcover import LABELS
from .map_generation import pack,zero_head
from .native import resize

MODES=("categorical","onepass")
K=len(LABELS)


def evidence(task,frames,clues,rgb,mask,aux):
    if task=="segment":
        return aux["map_logits"],clues[:,:64],rgb.float()/127.5-1
    if task!="change" or len(rgb)!=2 or len(frames)!=2:
        raise ValueError("Expected a co-registered pair")
    return mask,(frames[:1]-frames[1:]).abs(),(rgb[:1].float()-rgb[1:].float()).abs()/255


class RasterHead(nn.Module):
    """One shared generative core, separate 11-class and two-class alphabets."""
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown map decoder")
        self.mode=mode
        self.code=nn.Embedding(K+3,4)   # land, binary, unknown
        self.obs=nn.ModuleList([conv(64+48+k,40,1) for k in (K,16)])
        self.encode=nn.Sequential(conv(40,40),conv(40,32))
        self.mix=nn.Sequential(conv(32+64+2,40,1),conv(40,32))
        self.context=nn.Sequential(conv(32,32),conv(32,32))
        self.refine=conv(64,32)
        self.out=nn.ModuleList([zero_head(32,16*k) for k in (K,2)])

    def condition(self,prior,features,rgb):
        h,w=rgb.shape[-2:]
        change=prior.shape[1]==1
        if len(prior)!=1 or prior.shape[1] not in (1,K) or len(features)!=1 or rgb.shape[:2]!=(1,3):
            raise ValueError("Expected one shared scene and its native prior")
        grid=pack(rgb.float(),4)
        if change:
            if prior.shape[-2:]!=(h,w):
                raise ValueError("Misregistered change logits")
            base=torch.cat((torch.zeros_like(prior),prior),1).float()
            clue=pack(prior.float().tanh(),4)
        else:
            base=resize(prior.float(),(h,w))
            clue=resize(prior.float(),grid.shape[-2:]).softmax(1)
        cond=torch.cat((resize(features.float(),grid.shape[-2:]),grid,clue),1)
        return self.encode(self.obs[int(change)](cond)),base

    def endpoint(self,context,state,t):
        scene,base=context
        change=int(base.shape[1]==2)
        ids=state+K*change if self.mode=="categorical" else torch.full_like(state,K+2)
        channels=pack(self.code(ids).permute(0,3,1,2),4)
        time=torch.ones_like(scene[:,:1])*(t if self.mode=="categorical" else 0.)
        x=self.mix(torch.cat((scene,channels,time,1-time),1))
        wide=self.context(F.avg_pool2d(x,4,4,ceil_mode=True))
        hidden=self.refine(torch.cat((x,resize(wide,x.shape[-2:])),1))
        h,w=base.shape[-2:]
        return base+F.pixel_shuffle(self.out[change](hidden).float(),4)[...,:h,:w]

    @torch.no_grad()
    def advance(self,logits,state,remaining,rng):
        u=torch.rand(state.shape,device=state.device,generator=rng)
        proposal=(logits.softmax(1).cumsum(1)<u[:,None]).sum(1).clamp_max(logits.shape[1]-1)
        take=torch.rand(state.shape,device=state.device,generator=rng)<1/remaining
        return torch.where(take,proposal,state)

    def sample(self,context,steps=4,seed=314159):
        if steps not in (1,4):
            raise ValueError("Use the one- or four-step evaluation protocol")
        base=context[1]
        rng=torch.Generator(device=base.device).manual_seed(seed)
        k=base.shape[1]
        state=torch.randint(k,base[:,0].shape,device=base.device,generator=rng)
        first=None
        if self.mode=="onepass":
            steps=1
        # Linear categorical interpolation. Resample with probability 1 / remaining
        # steps. At the endpoint use the MAP label, retaining logits for comparison.
        with torch.no_grad():
            for i in range(steps-1):
                logits=self.endpoint(context,state,i/steps)
                if i==0:
                    first=logits
                state=self.advance(logits,state,steps-i,rng)
        last=self.endpoint(context,state,(steps-1)/steps)
        return last,first if first is not None else last

    def objective(self,context,labels,*,geometry=False,rollout=False,objective=""):
        base=context[1]
        k=base.shape[1]
        y=labels.to(device=base.device,dtype=torch.long)
        if y.shape!=base[:,0].shape:
            raise ValueError("Wrong label grid")
        valid=y!=255
        truth=y.masked_fill(~valid,0)
        t=torch.rand((),device=base.device)
        noise=torch.randint(k,y.shape,device=y.device)
        keep=torch.rand(y.shape,device=y.device)<t
        state=torch.where(keep&valid,truth,noise)
        if rollout:
            # Half the batches train on the model's own prefix. Preserve a matched RNG
            # stream for the direct control. Never feed a validation label to sampling.
            draw=int(torch.randint(6,(),device="cpu"))
            if draw<3:
                state=noise
                with torch.no_grad():
                    for i in range(draw+1):
                        proposed=self.endpoint(context,state,i/4)
                        state=self.advance(proposed,state,4-i,None)
                t=(draw+1)/4
        logits=self.endpoint(context,state,t)
        ce=F.cross_entropy(logits,y,ignore_index=255,reduction="none")
        # Margin supervision at real boundaries only. Never form edges across NoData.
        edge=torch.zeros_like(valid)
        for axis in (1,2):
            a=truth.narrow(axis,1,y.size(axis)-1)
            b=truth.narrow(axis,0,y.size(axis)-1)
            diff=(a!=b)&valid.narrow(axis,1,a.size(axis))&valid.narrow(axis,0,a.size(axis))
            for start in (0,1):
                edge.narrow(axis,start,a.size(axis)).logical_or_(diff)
        weight=valid.float()*(1+edge.float())
        if k==2:
            weight=weight*(1+2*truth)
        pixel_ce=ce
        ce=(ce*weight).sum()/weight.sum().clamp_min(1)
        # Macro overlap includes present foreground classes. CE also penalizes hallucinations.
        p=logits.softmax(1)*valid[:,None]
        hit=p.gather(1,truth[:,None]).flatten()
        counts=p.new_zeros(k).scatter_add(0,truth.flatten(),valid.float().flatten())
        tp=p.new_zeros(k).scatter_add(0,truth.flatten(),hit)
        dice=1-(2*tp+1)/(counts+p.sum((0,2,3))+1)
        use=counts[1:]>0
        loss=ce+.3*(dice[1:]*use).sum()/use.sum().clamp_min(1)
        if geometry:
            loss=loss+.25*transition_loss(p,truth,valid)
        if objective:
            from .map_objectives import additional
            loss=loss+additional(objective,p,truth,valid,pixel_ce)
        return loss

    def forward(self,task,frames,clues,rgb,mask,aux):
        # At train time the complete land raster is supervised separately from binary queries.
        if task=="segment" and self.training:
            return mask,dict(aux,raster_inputs=evidence(task,frames,clues,rgb,mask,aux))
        context=self.condition(*evidence(task,frames,clues,rgb,mask,aux))
        result,first=self.sample(context)
        if task=="change":
            mask=result[:,1:]-result[:,:1]
        return mask,dict(aux,raster_logits=result,raster_first=first,raster_context=context)

    def loss(self,aux,inputs,objective=""):
        if "raster_inputs" in aux:
            return self.objective(self.condition(*aux["raster_inputs"]),inputs["land_target"][:,0],geometry=True,rollout=True,objective=objective)
        y=inputs["target"][:,0]
        return self.objective(aux["raster_context"],torch.where(y<0,255,y),geometry=True,rollout=True,objective=objective)


def transition_loss(p,y,valid):
    """Match true label transitions, including diagonals. Balance cuts and continuous runs."""
    total=0.
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        sx=slice(max(0,-dx),-dx if dx>0 else None)
        tx=slice(max(0,dx),dx if dx<0 else None)
        a=(...,slice(None,-dy or None),sx)
        b=(...,slice(dy,None),tx)
        keep=valid[a]&valid[b]
        cut=(y[a]!=y[b])&keep
        same=keep&~cut
        gap=.5*(p[a]-p[b]).abs().sum(1)
        total=total+((1-gap)*cut).sum()/cut.sum().clamp_min(1)
        total=total+(gap*same).sum()/same.sum().clamp_min(1)
    return total/4
