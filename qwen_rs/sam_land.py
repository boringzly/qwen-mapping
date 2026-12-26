"""SAM 3.1 image features mixed with frozen Qwen and FLUX features, without region proposals."""
from torch import nn
import torch
from torch.nn import functional as F


MODES = ("detector","interactive","dual")


class SamResidual(nn.Module):
    """Two SAM branches projected into the existing stride-8 semantic channels.

    Zero initialization keeps the original high-resolution decoder exactly intact on step zero.
    """
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown feature branch")
        self.mode = mode
        self.project = nn.Sequential(nn.BatchNorm2d(512,affine=False),
                                     nn.Conv2d(512,64,1,bias=False),nn.BatchNorm2d(64),nn.SiLU(),
                                     nn.Conv2d(64,32,1,bias=False))
        nn.init.zeros_(self.project[-1].weight)

    def forward(self,s):
        if s.ndim!=4 or s.shape[1]!=512:
            raise ValueError("Expected two 256-channel SAM grids")
        if self.mode!="dual":
            a,b = s.chunk(2,1)
            s = torch.cat([a,torch.zeros_like(b)] if self.mode=="detector" else [torch.zeros_like(a),b],dim=1)
        return self.project(s)


class SamLandDecoder(nn.Module):
    """Attach a spatial residual to a Qwen + FLUX pyramid. Encoders stay external and frozen."""
    def __init__(self,backbone,mode):
        super().__init__()
        self.backbone = backbone
        self.sam = SamResidual(mode)

    def forward(self,x,z,q,s):
        b = len(x)
        if x.shape!=(b,3,512,512) or q.shape!=(b,2048,32,32) or s.shape!=(b,512,64,64):
            raise ValueError("Input grids do not match the native satellite tile")
        if z.shape!=(b,32,64,64):
            raise ValueError("Invalid VAE grid")
        packed = torch.cat([F.pixel_unshuffle(F.avg_pool2d(x,2),4),z/3],1)
        v = F.interpolate(self.backbone.project(q),(64,64),mode="bilinear",align_corners=False)
        fused = torch.cat([packed,v+self.sam(s)],1).contiguous(memory_format=torch.channels_last)
        return self.backbone.core(fused)
