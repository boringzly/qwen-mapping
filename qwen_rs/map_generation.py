"""Satellite map extensions for the joint DINO adapter. Targets are only consumed by losses."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .evidence import conv
from .map_refiner import residual
from .native import resize


def zero_head(channels,outputs):
    layer = nn.Conv2d(channels,outputs,1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def pack(x,k):
    h,w = x.shape[-2:]
    return F.pixel_unshuffle(F.pad(x,(0,-w%k,0,-h%k)),k)


class CrossDepth(nn.Module):
    """Local cross-attention on Qwen pre-merger patches and co-registered DINO grids."""
    def __init__(self,visual):
        super().__init__()
        self.query = nn.ModuleList(conv(visual,32,1) for _ in range(3))
        self.key_value = nn.ModuleList(conv(1024,64,1) for _ in range(3))
        self.fuse = nn.Sequential(conv(3*64,64,1),conv(64,48),zero_head(48,32))

    def forward(self,qwen,dino):
        if len(qwen)!=3 or len(dino)!=3:
            raise ValueError("Expected three Qwen and DINO grids")
        maps = []
        for q,k,source,ref in zip(self.query,self.key_value,qwen,dino,strict=True):
            query = q(source.float())
            h,w = query.shape[-2:]
            kv = resize(k(ref.float()),(h,w))
            patches = F.unfold(F.pad(kv,(1,1,1,1),mode="replicate"),3)
            key,value = patches.reshape(len(query),64,9,h,w).chunk(2,dim=1)
            weights = ((query.unsqueeze(2)*key).sum(1,keepdim=True)/math.sqrt(32)).softmax(2)
            maps.extend((query,(value*weights).sum(2)))
        return self.fuse(torch.cat(maps,1))


class NativeLand(nn.Module):
    """Decode 1/4 semantic evidence and half-resolution detail into four independent subpixels."""
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(conv(32+11,32,1),conv(32,24))
        self.merge = nn.Sequential(conv(32+24+12+4,32,1),conv(32,24))
        self.edge = residual(24)
        self.mask = nn.Sequential(conv(24+4,16),residual(16))

    def forward(self,mask,z,x,rgb,aux):
        h,w = mask.shape[-2:]
        prob = aux["map_logits"].float().softmax(1)
        scene = self.context(torch.cat((x,prob),1))
        color = pack(rgb.float()/127.5-1,2)
        shared = torch.cat((color,resize(scene,z.shape[-2:])),1).expand(len(mask),-1,-1,-1)
        features = self.merge(torch.cat((z,shared,pack(mask.detach().float().tanh(),2)),1))
        edge = aux["edge"]+F.pixel_shuffle(self.edge(features),2)[...,:h,:w]
        p = mask.detach().float().sigmoid()
        band = .25+.5*edge.sigmoid()+p*(1-p)
        shift = self.mask(torch.cat((features,pack(edge.sigmoid(),2)),1))
        return mask+band*F.pixel_shuffle(shift,2)[...,:h,:w],dict(aux,edge=edge)


def hard_regions(logits,target):
    """Mine missed foreground and coherent false regions online at two native window sizes."""
    z = logits.float()
    t = target.to(z.device)
    if z.shape!=t.shape or z.shape[:2]!=(1,1):
        raise ValueError("Expected one co-registered change pair")
    p = z.sigmoid()
    fg = (t>0).float()
    bg = (t==0).float()
    # Unknown pixels and foreground have a two-pixel tolerance in negative selection.
    safe = 1-F.max_pool2d((t!=0).float(),5,1,2)
    def hardest(score,allowed):
        v = score.flatten().masked_fill(~allowed.flatten(),-torch.inf)
        pick = v.detach().topk(min(v.numel(),8)).indices
        chosen = v[pick]
        keep = torch.isfinite(chosen)
        return chosen.masked_fill(~keep,0).sum()/keep.sum().clamp_min(1)
    loss = 0.
    cost = torch.cat((fg,bg,p*fg,p*bg,F.softplus(-z)*fg,safe,
                      F.softplus(z)*p.detach().square()*safe),1)
    for side in (32,96):
        # Use actual valid counts, including partial tiles and tiny foreground specks.
        sums = F.avg_pool2d(cost,side,side//2,padding=side//2,divisor_override=1)
        n,b,hit,fp,miss,clean,risk = sums.chunk(7,1)
        overlap = 1-(2*hit+1)/(hit+n+fp+1)
        positive = hardest(overlap+.30*miss/n.clamp_min(1),n>0)
        negative = hardest(risk/clean.clamp_min(1), (clean>=side*side//8)&(n==0))
        loss = loss + .5*(positive+2*negative)
    # Give small missed pairs and difficult blank images extra weight without resampling.
    count = fg.sum()
    missed = (p.detach()*fg).sum()/count.clamp_min(1)
    small = (count>0)&(count*100<=(fg+bg).sum())
    false_area = ((p.detach()>.5)*safe).sum()/safe.sum().clamp_min(1)
    weight = 1+small*(1-missed)+(count==0)*(false_area*100).clamp(max=1)
    return weight*loss


class LabelHead(nn.Module):
    """Conditional signed-mask x0 prediction with four deterministic DDIM updates.

    RGB, text and dates have already been encoded. Only the small label net is iterated.
    The direct control uses the same layers and auxiliary objective with a blank state.
    """
    def __init__(self,mode):
        super().__init__()
        if mode not in ("direct","diffusion"):
            raise ValueError("Invalid label head")
        self.mode = mode
        self.condition = nn.Sequential(conv(32+16+1,32,1),conv(32,32))
        self.denoise = nn.Sequential(conv(32+16+2,32,1),conv(32,32),conv(32,24),zero_head(24,16))

    def clean(self,c,state,prior,angle):
        stamp = c[:,:1].new_ones(c[:,:1].shape)
        x = torch.cat((c,state,stamp*angle.cos(),stamp*angle.sin()),1)
        # Condition the clean-label logits on the trained decoder, preserving its initial output.
        return prior+self.denoise(x).float()

    def forward(self,task,z,mask,aux):
        h,w = mask.shape[-2:]
        prior = pack(mask.float(),4)
        native = F.avg_pool2d(z,2,2,ceil_mode=True)
        flag = torch.full_like(native[:,:1],float(task=="change"))
        c = self.condition(torch.cat((native,prior.detach().tanh(),flag),1))
        if self.mode=="direct":
            out = self.clean(c,torch.zeros_like(prior),prior,prior.new_zeros(()))
        else:
            # Local seed, fixed across sessions and shared by both prompts of the same image.
            rng = torch.Generator(device=prior.device).manual_seed(314159)
            state = torch.randn(prior[:1].shape,device=prior.device,generator=rng).expand_as(prior)
            # Stop gradients through the sampling history. Train all times separately in loss().
            with torch.no_grad():
                for i in (4,3,2):
                    now = prior.new_tensor(i*math.pi/8)
                    nxt = prior.new_tensor((i-1)*math.pi/8)
                    clean = (self.clean(c,state,prior,now)*.5).tanh()
                    noise = (state-now.cos()*clean)/now.sin()
                    state = nxt.cos()*clean+nxt.sin()*noise
            out = self.clean(c,state,prior,prior.new_tensor(math.pi/8))
        return F.pixel_shuffle(out,4)[...,:h,:w],dict(aux,label_condition=c,label_prior=prior)

    def loss(self,aux,target):
        # Truth is available only on this denoising path and never in the sampling loop.
        prior = aux["label_prior"].detach()
        t = target.to(prior.device)
        valid = pack((t>=0).float(),4)
        x0 = pack(((t>0).float()*2-1)*(t>=0),4)
        if x0.shape!=prior.shape:
            raise ValueError("Labels and predictions do not share a native grid")
        # Draw on both arms to match the random stream for the remaining training operations.
        a = torch.randint(1,5,(),device=t.device).float()*(math.pi/8)
        noise = torch.randn_like(prior)
        if self.mode=="direct":
            a = a*0
            state = torch.zeros_like(prior)
        else:
            state = a.cos()*x0+a.sin()*noise
        output = self.clean(aux["label_condition"],state,prior,a)
        weight = valid*(1+3*(x0>0).float())
        err = ((output*.5).tanh()-x0).square()
        return ((weight*err).sum((1,2,3))/weight.sum((1,2,3)).clamp_min(1)).sum()
