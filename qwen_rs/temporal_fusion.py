"""Native RGB change decoder with two ordered Qwen vision grids and optional VAE features."""
import torch
from torch import nn
from torch.nn import functional as F

from qwen_rs.change_expert import ChangeDecoder, compare, conv, merge

ARMS = ("qwen","joint","match")


def neighbor_difference(a,b):
    """Allow one cell of displacement only if cosine similarity beats the center by >0.1."""
    if a.shape!=b.shape or a.ndim!=4:
        raise ValueError("Mismatched dates")
    n,c,h,w = a.shape
    # Replicate padding avoids matching to an artificial zero beyond the image edge.
    pool = F.unfold(F.pad(b,(1,1,1,1),mode="replicate"),3).reshape(n,c,9,h*w)
    with torch.no_grad():
        unit = F.normalize(a.flatten(2),dim=1).unsqueeze(2)
        score = (unit*F.normalize(pool,dim=1)).sum(1)
        best,idx = score.max(1)
        idx = torch.where(best>score[:,4]+.1,idx,4)
    selected = pool.gather(2,idx[:,None,None,:].expand(-1,c,1,-1)).reshape(n,c,h,w)
    return (a-selected).abs()


def temporal_pair(x,match):
    if x.ndim!=4 or len(x)%2:
        raise ValueError("Expected interleaved dates")
    if not match:
        return compare(x)
    a,b = x[::2],x[1::2]
    # Retain the direct difference to avoid erasing a real, small neighboring change.
    delta = (a-b).abs()*.5 + (neighbor_difference(a,b)+neighbor_difference(b,a))*.25
    return torch.cat([delta,(a+b)*.5],1)


class TemporalFusion(ChangeDecoder):
    """Equal-size arms. A stride-eight skip keeps the local RGB branch unchanged."""
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Invalid comparison")
        self.arm = arm
        self.project = nn.Sequential(nn.BatchNorm2d(2048,affine=False),conv(2048,32,1))
        self.bridge = conv(64,48,1)

    def forward(self,packed,vision):
        if packed.ndim!=4 or packed.shape[1]!=80 or len(packed)%2:
            raise ValueError("Expected interleaved RGB and optional VAE")
        n,_,h,w = packed.shape
        if h%4 or w%4 or vision.shape!=(n,2048,h//2,w//2):
            raise ValueError("Expected a co-registered stride-16 feature grid")
        if self.arm=="qwen" and torch.count_nonzero(packed[:,48:]):
            raise ValueError("VAE disabled for this arm")
        context = self.bridge(temporal_pair(self.project(vision),self.arm=="match"))
        a = self.low(compare(self.stem(packed)))
        a = a + F.interpolate(context,a.shape[-2:],mode="bilinear",align_corners=False)
        b = self.mid(a)
        c = self.high(b)
        d = self.mid_up(merge(b,c))
        f = self.low_up(merge(a,d))
        local = F.pixel_unshuffle(F.pixel_shuffle(packed[:,:48],4),2)
        return self.head(torch.cat([f,compare(local)],1))
