"""Instruction-conditioned native RGB features inside the Qwen mask decoder."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .native import resize
from .specialist import Specialist


SOURCES = {
    "land": "94b378f289022bd3c1e9c072ab10fde1ee1a77d0536d482b40475f87f3cffe24",
    "change": "2caf3028fc37e85407ed144be3504e104468ef3428262d10dd21971b2cc81f95",
}


def conv(a, b, k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.GroupNorm(8,b),nn.SiLU())


@torch.no_grad()
def pyramid(net, frames):
    """Expose stride-2/4 features and the two pre-difference grids from the RGB specialist."""
    if net.training or frames.ndim!=4 or frames.dtype!=torch.uint8 or frames.shape[1]!=3:
        raise ValueError("Expected native uint8 frames and a fixed evaluation encoder")
    z = (frames.float()/255-net.mean)/net.std
    skips, grids = [], []
    for i,(encode,project) in enumerate(zip(net.encoder,net.project,strict=True)):
        z = encode(z)
        if i in (1,2):
            grids.append(z)
        if net.task=="change":
            if len(z)!=2:
                raise ValueError("Change features require two frames")
            a,b = z.chunk(2)
            f = torch.cat(((a-b).abs(),(a+b)*.5),1)
        else:
            f = z
        skips.append(project(f))
    x = skips.pop()
    for up,skip in zip(net.up,reversed(skips),strict=True):
        x = up(torch.cat((resize(x,skip.shape[-2:]),skip),1))
        if x.shape[1]==64:
            mid = x
    # Average the four subpixel logits, without materializing a full RGB-sized class cube.
    scores = net.head[0](x).unflatten(1,(-1,4)).mean(2)
    return x,mid,scores,grids


def displacement(grid, search):
    """Both directions, fixed center plus a 3x3 correspondence distribution. No circular padding."""
    if grid.ndim!=4 or len(grid)!=2:
        raise ValueError("Expected a feature grid per date")
    z = F.normalize(grid.float(),dim=1)
    h,w = grid.shape[-2:]
    ref = F.pad(z.flip(0),(1,1,1,1),mode="replicate")
    if search:
        # Keep the center and all offsets. Small differences cannot be removed by a warp.
        scores = torch.cat([(z*ref[:,:,dy:dy+h,dx:dx+w]).sum(1,keepdim=True)
                            for dy in range(3) for dx in range(3)],1)
    else:
        # Control has the same channel count and only sees co-located similarities.
        scores = (z*z.flip(0)).sum(1,keepdim=True).expand(-1,9,-1,-1)
    return torch.cat((scores.mean(0,keepdim=True),scores.amax(1,keepdim=True).mean(0,keepdim=True)),1)


def prototypes(mid, probs):
    """Pool class-conditioned values within each frame, with low support shrunk toward zero."""
    classes = F.adaptive_avg_pool2d(probs,mid.shape[-2:]).flatten(2)
    mass = classes.sum(-1,keepdim=True)
    memory = (classes @ mid.flatten(2).transpose(1,2))/(mass+1.)
    return (memory.transpose(1,2) @ classes).reshape_as(mid)


class EvidenceDecoder(nn.Module):
    """One adapter contains fixed RGB pyramids and trainable text-conditioned residuals."""
    def __init__(self,width,mode,*,visual=1024,**options):
        super().__init__()
        if mode not in range(1,14):
            raise ValueError("Unknown RGB fusion mode")
        self.mode = mode
        self.frozen = nn.ModuleDict({k:Specialist(k).requires_grad_(False).eval() for k in SOURCES})
        self.segment = conv(64+64+11,64,1)
        self.change = conv(64+20+22+1,64,1)
        self.prompt = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
        self.global_map = conv(64,32,1)
        self.merge = nn.Sequential(conv(64+32,64),conv(64,32))
        self.local = conv(32+24+32+1,32,1)
        self.masks = nn.ModuleDict({k:nn.Sequential(conv(32,24),nn.Conv2d(24,4,1))
                                    for k in ("segment","change")})
        for m in self.masks.values():
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)
        if mode>=3:
            from .map_refiner import MapRefiner
            self.refiner = MapRefiner(width,4 if mode>=6 else mode)
        if mode>=7:
            from .scene_time import SceneTime
            self.scene_time = SceneTime(width,mode,visual=visual,**options)
        if mode==6:
            from .geo import GeoFusion
            self.geo = GeoFusion(width)

    def train(self,mode=True):
        super().train(mode)
        self.frozen.eval()
        return self

    def initialize(self,root,digest_train):
        """Load fixed, train-only provenance once. Inference/resume use the joint checkpoint."""
        from .map_supervision import digest
        for k,expected in SOURCES.items():
            folder = Path(root)/k
            meta = json.loads((folder/"checked.json").read_text())
            path = folder/"expert.safetensors"
            if (meta["plan"]["task"]!=k or meta["plan"]["train"]!=digest_train
                    or meta["sha"]!=expected or digest(path)!=expected):
                raise ValueError("Unexpected specialist weights or training split")
            self.frozen[k].load_state_dict(load_file(str(path)),strict=True)

    def observe(self,frames,task):
        if task not in self.masks or len(frames)!=(2 if task=="change" else 1):
            raise ValueError("Wrong task or date count")
        fine,mid,scores,_ = pyramid(self.frozen["land"],frames)
        if self.mode>=7:
            extra = mid if task=="change" else self.scene_time.observe(frames)
        p = scores.float().softmax(1)
        if task=="segment":
            context = prototypes(mid,p) if self.mode>=2 else F.avg_pool2d(mid,3,1,1,count_include_pad=False)
            clues = torch.cat((mid,context,F.adaptive_avg_pool2d(p,mid.shape[-2:])),1)
        else:
            a,b = p.chunk(2)
            semantic = torch.cat(((a-b).abs(),(a+b)*.5),1)
            fine,mid,raw,dates = pyramid(self.frozen["change"],frames)
            shape = mid.shape[-2:]
            match = [resize(displacement(v,self.mode>=2),shape) for v in dates]
            clues = torch.cat((mid,*match,F.adaptive_avg_pool2d(semantic,shape),
                               F.adaptive_avg_pool2d(raw.sigmoid(),shape)),1)
        if self.mode==6:
            return fine,(clues,self.geo.observe(frames))
        if self.mode>=7:
            return fine,(clues,extra)
        return fine,clues

    def forward(self,fine,clues,features,scene,language,prior,task,classes=None,maps=None,rgb=None):
        if self.mode>=6:
            clues,levels = clues
        size = fine.shape[-2:]
        b = len(language)
        y = self.segment(clues) if task=="segment" else self.change(clues)
        gain,bias = self.prompt(language).chunk(2,dim=1)
        y = y*(1+gain.tanh()[:,:,None,None])+bias[:,:,None,None]
        guide = resize(self.global_map(scene),y.shape[-2:])
        x = self.merge(torch.cat((y,guide),1))
        z = self.local(torch.cat((fine.expand(b,-1,-1,-1),features,resize(x,size),
                                  resize(prior,size).tanh()),1))
        change = F.pixel_shuffle(self.masks[task](z),2)
        mask = prior + change[...,:prior.shape[-2],:prior.shape[-1]]
        if self.mode>=3:
            mask,aux = self.refiner(task,mask,z,clues,language,classes)
            if self.mode==6:
                return self.geo(levels,mask,z,clues,language,aux)
            if self.mode>=7:
                return self.scene_time(task,levels,mask,z,clues,language,aux,maps,rgb)
            return mask,aux
        return mask
