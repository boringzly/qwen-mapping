"""Independent RGB detail and multi-encoder context paths for dense land cover."""
import math

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("path_square", "path_cross")


class SpatialFilter(nn.Module):
    """Equal learned taps per channel on a local square or two intersecting strips."""
    def __init__(self, channels, cross):
        super().__init__()
        self.cross = cross
        self.weight = nn.Parameter(torch.empty(channels,25))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self,x):
        w = self.weight
        n = len(w)
        if not self.cross:
            return F.conv2d(x,w.reshape(n,1,5,5),padding=2,groups=n)
        # Centre tap 12 is shared spatially, applied once on the horizontal axis.
        row = torch.cat((w[:,:6],w[:,12:13],w[:,19:]),1).reshape(n,1,1,13)
        col = torch.cat((w[:,6:12],torch.zeros_like(w[:,12:13]),w[:,13:19]),1).reshape(n,1,13,1)
        return (F.conv2d(x,row,padding=(0,6),groups=n)
                + F.conv2d(x,col,padding=(6,0),groups=n))


def project(a,b,k=1,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class Block(nn.Module):
    def __init__(self,c,cross):
        super().__init__()
        self.path = nn.Sequential(SpatialFilter(c,cross),nn.BatchNorm2d(c),project(c,2*c),
                                  nn.Conv2d(2*c,c,1,bias=False),nn.BatchNorm2d(c))

    def forward(self,x):
        return F.silu(x+self.path(x))


def fuse(x,coarse):
    up = F.interpolate(coarse,x.shape[-2:],mode="bilinear",align_corners=False)
    return torch.cat((x,up),1).contiguous(memory_format=torch.channels_last)


class LandPaths(nn.Module):
    """Keep SAM at stride 8, Qwen at 16, and unaveraged RGB at 4 until top-down fusion."""
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown spatial path")
        cross = arm=="path_cross"
        self.rgb = nn.Sequential(project(48,32),Block(32,cross))
        self.sam = nn.Sequential(nn.BatchNorm2d(512,affine=False),project(512,64))
        self.flux = nn.Sequential(nn.BatchNorm2d(32,affine=False),project(32,32))
        self.qwen = nn.Sequential(nn.BatchNorm2d(2048,affine=False),project(2048,96))
        self.mid = nn.Sequential(project(96,80),Block(80,cross))
        self.reduce = project(80,80,3,2)
        self.scene = nn.Sequential(project(176,128),Block(128,False),Block(128,False))
        self.coarse = nn.Sequential(project(128,128,3,2),Block(128,False))
        self.high = nn.Sequential(project(256,96),Block(96,False))
        self.merge = nn.Sequential(project(176,64),Block(64,cross))
        self.out = nn.Sequential(project(96,48),Block(48,cross),
                                 nn.Conv2d(48,44,1),nn.PixelShuffle(2))

    def forward(self,x,z,q,s):
        b = len(x)
        if (x.shape!=(b,3,512,512) or z.shape!=(b,32,64,64)
                or q.shape!=(b,2048,32,32) or s.shape!=(b,512,64,64)):
            raise ValueError("Mismatched RGB, FLUX, Qwen or SAM grid")
        rgb = self.rgb(F.pixel_unshuffle(x,4).contiguous(memory_format=torch.channels_last))
        mid = self.mid(torch.cat((self.sam(s),self.flux(z)),1))
        scene = self.scene(torch.cat((self.reduce(mid),self.qwen(q)),1))
        high = self.high(fuse(scene,self.coarse(scene)))
        return self.out(fuse(rgb,self.merge(fuse(mid,high))))
