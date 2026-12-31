"""Shared cartographic refinement and direct line-segment decoder for frozen 4B features."""
import torch
from torch import nn
from torch.nn import functional as F

from .evidence import conv
from .native import resize

KINDS=("building","road","land","change")
LINE=8


def margin(z,index):
    rest=torch.cat((z[:,:index],z[:,index+1:]),1)
    return z[:,index:index+1]-rest.amax(1,keepdim=True)


def condition(pred,native,kind):
    if kind not in KINDS or pred["task"]!=("change" if kind=="change" else "segment") or pred["output"] is None:
        raise ValueError("Unsupported instruction for cartography")
    x=native.float()/255
    if kind=="change":
        a,b=x.chunk(2)
        z=pred["output"].float()
        return z,(b-a).abs(),.5*(a+b)
    if kind=="land":
        z=margin(resize(pred["raster"].float(),x.shape[-2:]),6)
    else:
        z=pred["output"].float()
    return z,x,x


def context(z,k):
    return F.avg_pool2d(z,k,1,k//2,count_include_pad=False)


class Roof(nn.Module):
    """Read the satellite tokens directly. A shallow RGB path locates sub-token edges."""
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Conv2d(1024,48,1),nn.SiLU())
        self.semantic=nn.Conv2d(48,1,1)
        self.rgb=nn.Sequential(conv(7,16),conv(16,16))
        self.fuse=nn.Sequential(conv(64,32),conv(32,24))
        self.refine=nn.Sequential(conv(24+16,16),nn.Conv2d(16,1,1))
        self.endpoints=nn.Sequential(conv(24,24),nn.Conv2d(24,5,1))
        with torch.no_grad():
            self.endpoints[-1].bias.copy_(torch.tensor([-2.,-1.,0.,1.,0.]))

    def forward(self,z,rgb,tokens):
        features=F.layer_norm(tokens.float().movedim(1,-1),(1024,)).movedim(-1,1)
        code=self.project(features)
        pool=lambda x,k:F.avg_pool2d(x,k,k,ceil_mode=True)
        low=pool(rgb.float(),4)
        fine=self.rgb(torch.cat((low,low-context(low,5),pool(z.sigmoid(),4)),1))
        half=pool(fine,2)
        y=self.fuse(torch.cat((resize(code,half.shape[-2:]),half),1))
        detail=self.refine(torch.cat((resize(y,fine.shape[-2:]),fine),1))
        logits=resize(self.semantic(code),z.shape[-2:])+resize(detail,z.shape[-2:])+.19*z
        return logits,self.endpoints(y)


def roof_inputs(net,inputs,native):
    with torch.no_grad():
        tokens=net.evidence_decoder.scene_time.observe(native)
    return inputs[:2]+(tokens[-1] if isinstance(tokens,tuple) else tokens,)


class Dedicated(nn.Module):
    """Separate trainable refiners within the same adapter. Keep confident road and CD pixels stable."""
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleDict({kind:Cartography() for kind in KINDS})

    def forward(self,z,rgb,photo,kind):
        if kind=="building" and isinstance(self.layers[kind],Roof):
            return self.layers[kind](z,rgb,photo)
        y,vector=self.layers[kind](z,rgb,photo,kind)
        residual=y-z
        if kind=="building":
            # The aerial foreground is far below zero even on annotated roofs in the training split.
            return .27*z-.45+1.45*residual,vector
        bound=dict(road=.65,land=.9,change=1.)[kind]
        return z+bound*torch.tanh(residual/bound),vector


def make_head(version):
    if version==1:
        return Cartography()
    if version==2:
        return Dedicated()
    if version==3:
        net=Dedicated()
        net.layers["building"]=Roof()
        return net
    raise ValueError("Unknown cartographic decoder")


class Cartography(nn.Module):
    """An image and a Qwen-conditioned score field produce logits and native XY endpoints."""
    def __init__(self):
        super().__init__()
        self.stem=conv(3+3+3+4,24)
        self.kind=nn.Embedding(len(KINDS),48)
        self.down=nn.Sequential(conv(24,32),conv(32,32))
        self.wide=nn.Sequential(conv(32,32),conv(32,32))
        self.merge=nn.Sequential(conv(24+32,24),conv(24,16))
        self.fine=nn.Sequential(conv(16+3+1,8,1),nn.Conv2d(8,1,1))
        self.vector=nn.Sequential(conv(32+16+1,32),conv(32,16,1),nn.Conv2d(16,5,1))
        nn.init.zeros_(self.fine[-1].weight)
        nn.init.zeros_(self.fine[-1].bias)
        with torch.no_grad():
            self.vector[-1].bias.copy_(torch.tensor([-2.,-1.,0.,1.,0.]))

    def forward(self,z,rgb,photo,kind):
        if z.shape[:2]!=(1,1) or z.shape[-2:]!=rgb.shape[-2:] or rgb.shape!=photo.shape:
            raise ValueError("Inconsistent native grid")
        z,rgb,photo=z.float(),rgb.float(),photo.float()
        pool=lambda x,k:F.avg_pool2d(x,k,k,ceil_mode=True)
        p=z.sigmoid()
        low=pool(rgb,2)
        light=pool(photo,2)
        prior=pool(p,2)
        maximum=F.max_pool2d(p,2,2,ceil_mode=True)
        inputs=torch.cat((low,light,low-context(low,5),prior,maximum,context(prior,5),
                          pool((z/4).tanh(),2)),1)
        gain,shift=self.kind.weight[KINDS.index(kind)].chunk(2)
        x=self.stem(inputs)*(1+gain.tanh()[None,:,None,None])+shift[None,:,None,None]
        mid=self.down(pool(x,2))
        coarse=pool(mid,2)
        mix=mid+resize(self.wide(coarse),mid.shape[-2:])
        y=self.merge(torch.cat((x,resize(mix,x.shape[-2:])),1))
        fine=torch.cat((resize(y,z.shape[-2:]),rgb-resize(low,z.shape[-2:]),p),1)
        # Bounded correction preserves strong old evidence and avoids pixel-shuffle artifacts.
        result=z+5*torch.tanh(self.fine(fine)/5)
        # No thresholded mask, traced contour, or line fitting enters the vector branch.
        vector=self.vector(torch.cat((coarse,pool(y,4),pool(p,LINE)),1))
        return result,vector


def line_segments(vector,shape,threshold=.5):
    """Decode two XY points per confident grid cell, in continuous image coordinates."""
    h,w=shape
    score=vector[0,0].float().sigmoid()
    ij=torch.nonzero(score>=threshold)
    xy=ij.flip(1)
    pts=vector[0,1:].permute(1,2,0)[score>=threshold].float().reshape(-1,2,2)
    pts=xy[:,None]*LINE+.5+pts.sigmoid()*(LINE-1)
    pts[...,0].clamp_(0,w-.5)
    pts[...,1].clamp_(0,h-.5)
    keep=(pts[:,0]-pts[:,1]).square().sum(1)>1e-8
    return torch.cat((pts.flatten(1),score[score>=threshold][:,None]),1)[keep]
