"""Frozen SSL4EO-S12 RGB features and a separately supervised, additive change proposal."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from .evidence import conv
from .map_refiner import peak, residual
from .native import resize
from .proposals import local_mask_loss, hard_negative_loss

# TorchGeo derivative of SSL4EO-S12, CC BY 4.0. See docs/GEO.md for source and transformations.
SOURCE = "2b57ba8b9964dbe1c409aac1bb79b4d97c19c874ffe7934799b7c8ad94ff85f0"
FILE = Path("/models/ssl4eo/resnet50_sentinel2_rgb_moco-2b57ba8b.pth")


def pretrained(path=FILE):
    from .map_supervision import digest
    if digest(path)!=SOURCE:
        raise ValueError("Unexpected SSL4EO-S12 checkpoint")
    return torch.load(path,weights_only=True,map_location="cpu")


def cell_loss(score,target,stride):
    """Train occupancy and mine the highest scoring valid background cells at each scale."""
    pos = peak((target>0).float(),stride)>0
    neg = ~pos & (peak((target<0).float(),stride)==0)
    if score.shape!=pos.shape:
        raise ValueError("Wrong proposal stride")
    x = score.float()
    hit = (F.softplus(-x)*pos).sum()/pos.sum().clamp_min(1)
    bg = F.softplus(x)*neg
    hard = bg.flatten().topk(max(1,bg.numel()//32)).values
    return hit+.5*bg.sum()/neg.sum().clamp_min(1)+.5*hard.mean()


def rescue_loss(aux,target):
    z = aux["rescue"].float()
    t = target.to(z.device)
    # Do not let the many already correct foreground pixels hide small false negatives.
    missed = ((t>0) & (aux["base"]<=0)).float()
    recall = (F.softplus(-z)*missed).sum()/missed.sum().clamp_min(1)
    return (.06*cell_loss(aux["near"],t,4)+.04*cell_loss(aux["wide"],t,16)
            +.14*local_mask_loss(z,t)+.06*recall+.14*hard_negative_loss(z,t))


class GeoFusion(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encoder = resnet50(weights=None)
        self.encoder.fc = nn.Identity()
        self.encoder.requires_grad_(False).eval()
        self.proj = nn.ModuleList(conv(n,32,1) for n in (256,512,1024,2048))
        self.merge = nn.Sequential(conv(128,64,1),conv(64,32))
        self.text = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64))
        self.semantic = nn.Sequential(conv(32+11,32),nn.Conv2d(32,11,1))
        nn.init.zeros_(self.semantic[-1].weight)
        nn.init.zeros_(self.semantic[-1].bias)
        self.detail = nn.Sequential(conv(32+32+11+2,32,1),conv(32,24))
        self.edge = residual(24)
        self.land = nn.Sequential(conv(25,24),residual(24))
        self.diff = nn.Sequential(conv(64+107,48,1),conv(48,32))
        self.near = nn.Conv2d(32,1,1)
        self.wide = nn.Sequential(conv(64,24),nn.Conv2d(24,1,1))
        self.pixel = nn.Sequential(conv(32+32+1,32,1),conv(32,24),residual(24))
        nn.init.constant_(self.pixel[-1].bias,-4.)

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def observe(self,frames):
        net = self.encoder
        if net.training or frames.dtype!=torch.uint8 or frames.shape[1]!=3:
            raise ValueError("Expected fixed RGB encoder and uint8 pixels")
        x = net.maxpool(net.relu(net.bn1(net.conv1(frames.float()/255))))
        levels = []
        for block in (net.layer1,net.layer2,net.layer3,net.layer4):
            x = block(x)
            levels.append(x)
        return tuple(levels)

    def forward(self,levels,mask,native,clues,text,aux):
        size = native.shape[-2:]
        h,w = mask.shape[-2:]
        def full(z):
            return F.pixel_shuffle(z,2)[...,:h,:w].float()
        aligned = [resize(f(x),clues.shape[-2:]) for f,x in zip(self.proj,levels,strict=True)]
        y = self.merge(torch.cat(aligned,1))
        prior = peak(mask.detach().float().sigmoid(),2)
        if aux is not None:
            # Share the map across queries but adapt the fine boundary separately for each prompt.
            logits = aux["map_logits"]
            logits = logits+self.semantic(torch.cat((y,logits.softmax(1)),1))
            gain,bias = self.text(text).chunk(2,1)
            query = y*(1+gain.tanh()[:,:,None,None])+bias[:,:,None,None]
            prob = resize(logits.softmax(1),size).expand(len(text),-1,-1,-1)
            x = self.detail(torch.cat((native,resize(query,size),prob,prior,peak(aux["edge"].sigmoid(),2)),1))
            edges = aux["edge"]+full(self.edge(x))
            shift = self.land(torch.cat((x,peak(edges.sigmoid(),2)),1))
            return mask+full(shift),dict(map_logits=logits,edge=edges)
        # No positive crop is required. Shared projections and symmetric date statistics
        # give dense 4px triggers, with 16px context verification and a separate pixel mask.
        a,b = y.chunk(2)
        feat = self.diff(torch.cat(((a-b).abs(),(a+b)*.5,clues),1))
        near = self.near(feat)
        wide = self.wide(torch.cat((peak(feat,4),F.avg_pool2d(feat,4,4,ceil_mode=True)),1))
        raw = full(self.pixel(torch.cat((native,resize(feat,size),prior),1)))
        penalty = sum(F.softplus(-s.float()).repeat_interleave(k,-2).repeat_interleave(k,-1)[...,:h,:w]
                      for s,k in ((near,4),(wide,16)))
        rescue = raw-penalty
        # Never subtract from the contemporaneous main mask. Shared weights can still
        # move relative to the prior checkpoint, so the audit also tracks newly lost pairs.
        return torch.maximum(mask.float(),rescue),dict(base=mask.detach(),rescue=rescue,near=near,wide=wide)
