"""Symmetric binary change decoder for paired native-grid RGB and optional frozen latents."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(c,d,k=3,s=1):
    return nn.Sequential(nn.Conv2d(c,d,k,s,k//2,bias=False),nn.BatchNorm2d(d),nn.SiLU())


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.branch = nn.Sequential(conv(d,d),nn.Conv2d(d,d,3,padding=1,bias=False),nn.BatchNorm2d(d))

    def forward(self,x):
        return F.silu(x+self.branch(x))


def packed_pair(images,latent=None):
    """B x 2 x H x W x RGB, paired with B x 2 x 32 x H/8 x W/8 or no latent."""
    if images.ndim!=5 or images.shape[1]!=2 or images.shape[-1]!=3 or images.dtype!=torch.uint8:
        raise ValueError("Expected two uint8 RGB frames")
    b,_,h,w,_ = images.shape
    if h%8 or w%8:
        raise ValueError("Grid must be divisible by eight")
    x = images.flatten(0,1).permute(0,3,1,2).float()/127.5-1
    local = F.pixel_unshuffle(F.avg_pool2d(x,2),4)
    if latent is None:
        z = local.new_zeros(2*b,32,h//8,w//8)
    else:
        if latent.shape!=(b,2,32,h//8,w//8) or not torch.isfinite(latent).all():
            raise ValueError("Mismatched or nonfinite latent")
        z = latent.flatten(0,1).float()/3
    return torch.cat([local,z],1).contiguous(memory_format=torch.channels_last)


def compare(x):
    a,b = x[0::2],x[1::2]
    return torch.cat([(a-b).abs(),(a+b)*.5],1)


def merge(a,b):
    return torch.cat([a,F.interpolate(b,a.shape[-2:],mode="bilinear",align_corners=False)],1)


class ChangeDecoder(nn.Module):
    """Shared per-date filters, symmetric comparison and a stride-four local RGB skip."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(80,32,1),Block(32))
        self.low = nn.Sequential(conv(64,48,1),Block(48))
        self.mid = nn.Sequential(conv(48,72,3,2),Block(72))
        self.high = nn.Sequential(conv(72,96,3,2),Block(96),Block(96))
        self.mid_up = nn.Sequential(conv(168,64,1),Block(64))
        self.low_up = nn.Sequential(conv(112,48,1),Block(48),nn.Conv2d(48,96,1),nn.PixelShuffle(2))
        self.head = nn.Sequential(conv(48,24,1),conv(24,24),nn.Conv2d(24,4,1),nn.PixelShuffle(2))

    def forward(self,packed):
        if packed.ndim!=4 or packed.shape[0]%2 or packed.shape[1]!=80:
            raise ValueError("Expected even number of 80-channel feature grids")
        a = self.low(compare(self.stem(packed)))
        b = self.mid(a)
        c = self.high(b)
        d = self.mid_up(merge(b,c))
        f = self.low_up(merge(a,d))
        local = F.pixel_unshuffle(F.pixel_shuffle(packed[:,:48],4),2)
        return self.head(torch.cat([f,compare(local)],1))


def predict(model,images,latent=None):
    z = model(packed_pair(images,latent))
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite prediction")
    return F.interpolate(z,images.shape[2:4],mode="bilinear",align_corners=False)[:,0]>=0
