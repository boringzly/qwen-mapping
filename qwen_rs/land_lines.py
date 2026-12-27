"""Native-grid class corrections. Targets are used only in the training loss."""
import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("line_average", "line_native", "line_thin")
RADIUS = 3
HALO = 8
THIN_WEIGHT = .30


def quadrant(x, field, trim=False):
    """Split a tile into four loss regions, including real context at their internal edges."""
    if field not in range(4) or x.ndim < 3:
        raise ValueError("Expected a tile and a quadrant number")
    side = x.shape[-1]
    if x.shape[-2] != side or side not in (512, 256, 264):
        raise ValueError("Misaligned tile")
    if trim:
        if side != 264:
            raise ValueError("Expected a native prediction with its context")
        start = (0, HALO)
        width = 256
    else:
        if side == 264:
            raise ValueError("Already cropped")
        width = 264*side//512
        start = (0, side-width)
    y,x0 = start[field//2],start[field%2]
    return x[...,y:y+width,x0:x0+width]


def narrow_regions(y):
    """Thin cross-sections and their two-pixel surround. Never look across unknown labels."""
    if y.ndim != 3 or min(y.shape[-2:]) <= 2*RADIUS:
        raise ValueError("Expected categorical target tiles")
    valid = y != 255
    thin = torch.zeros_like(valid)
    for axis in (1,2):
        a = y.transpose(axis,2)
        middle = a[:,:,RADIUS:-RADIUS]
        ray = a.unfold(2,2*RADIUS+1,1)
        candidates = (ray!=255).all(-1) & (ray[...,0]!=middle) & (ray[...,-1]!=middle)
        thin.transpose(axis,2)[:,:,RADIUS:-RADIUS] |= candidates
    around = F.max_pool2d(thin[:,None].float(),5,1,2)[:,0]>0
    return thin,around & ~thin & valid


def objective(logits,y,regions=None):
    if logits.shape != (len(y),11,*y.shape[1:]) or y.ndim != 3:
        raise ValueError("Inconsistent native targets")
    valid = y!=255
    weights = logits.new_tensor([.6,1.,1.,1.3,1.4,1.2,2.2,1.8,1.5,1.1,1.3])
    loss = F.cross_entropy(logits,y.long(),weight=weights,ignore_index=255,reduction="none")
    total = loss.sum()/valid.sum().clamp_min(1)
    if regions is not None:
        a,b = regions
        if a.shape!=y.shape or b.shape!=y.shape or a.dtype!=torch.bool or b.dtype!=torch.bool:
            raise ValueError("Invalid spatial weights")
        for zone in (a,b):
            mask = zone & valid
            total = total + (.5*THIN_WEIGHT)*(loss*mask).sum()/mask.sum().clamp_min(1)
    return total


class LineDecoder(nn.Module):
    """Stride-two semantic logits plus subpixel image contrasts and three spatial convolutions."""
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown refinement")
        self.average = arm==ARMS[0]
        self.project = nn.Sequential(nn.BatchNorm2d(35,affine=False),
            nn.Conv2d(35,32,1,bias=False),nn.BatchNorm2d(32),nn.SiLU())
        self.context = nn.Sequential(
            nn.Conv2d(32,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1,bias=False),nn.BatchNorm2d(32))
        self.head = nn.Sequential(nn.SiLU(),nn.Conv2d(32,44,3,padding=1),nn.PixelShuffle(2))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def forward(self,logits,rgb):
        if logits.ndim!=4 or logits.shape[1]!=11 or rgb.shape!=(len(logits),3,2*logits.size(2),2*logits.size(3)):
            raise ValueError("Incompatible RGB and semantic grids")
        if self.average:
            rgb = F.interpolate(F.avg_pool2d(rgb,2),scale_factor=2,mode="nearest")
        detail = rgb-F.avg_pool2d(rgb,5,1,2,count_include_pad=False)
        packed = F.pixel_unshuffle(torch.cat([rgb,detail],1),2)
        x = self.project(torch.cat([logits,packed],1).contiguous(memory_format=torch.channels_last))
        delta = self.head(x+self.context(x))
        return F.interpolate(logits,scale_factor=2,mode="bilinear",align_corners=False)+delta
