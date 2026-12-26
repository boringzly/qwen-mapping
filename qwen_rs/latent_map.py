"""Generate a spatial FLUX.2 VAE map from a Qwen-conditioned satellite decoder."""
import torch
from torch import nn
from torch.nn import functional as F


class LatentMap(nn.Module):
    """Learn a local offset to the palette expectation on the original stride-eight grid."""
    def __init__(self, backbone, anchors):
        super().__init__()
        if anchors.shape!=(11,32) or not torch.isfinite(anchors).all():
            raise ValueError("Expected eleven frozen color codes")
        self.backbone = backbone
        self.register_buffer("anchors",anchors.detach().float().clone())
        self.offset = nn.Sequential(
            nn.Conv2d(11*16+32+32,64,1,bias=False),nn.BatchNorm2d(64),nn.SiLU(),
            nn.Conv2d(64,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.SiLU(),
            nn.Conv2d(64,32,1))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self,x,z,q):
        if x.ndim!=4 or x.shape[1:]!=(3,512,512) or z.shape!=(len(x),32,64,64) or q.shape!=(len(x),2048,32,32):
            raise ValueError("Misaligned satellite features")
        local = F.pixel_unshuffle(F.avg_pool2d(x,2),4)
        vision = F.interpolate(self.backbone.project(q),(64,64),mode="bilinear",align_corners=False)
        fused = torch.cat((local,z/3,vision),1).contiguous(memory_format=torch.channels_last)
        logits = self.backbone.core(fused)
        return logits,*self.synthesize(logits,z,vision)

    def synthesize(self,logits,z,vision):
        probs = logits.softmax(1)
        weights = F.avg_pool2d(probs,4)
        base = F.conv2d(weights,self.anchors.T[:,:,None,None])
        # The subpixel layout is retained instead of being reduced to a histogram.
        inputs = torch.cat((F.pixel_unshuffle(probs,4),z/3,vision),1)
        delta = self.offset(inputs.contiguous(memory_format=torch.channels_last))
        return base,delta


def map_loss(pred,goal,labels):
    if (pred.ndim!=4 or pred.shape!=goal.shape or pred.shape[1]!=32 or
            labels.shape!=(len(pred),pred.shape[2]*8,pred.shape[3]*8)):
        raise ValueError("Label codes do not match the projected grid")
    # A partially ignored cell must not encourage a black patch at a void boundary.
    valid = F.max_pool2d((labels==255).float()[:,None],8)==0
    dist = F.smooth_l1_loss(pred,goal,reduction="none").mean(1,keepdim=True)
    return (dist*valid).sum()/valid.sum().clamp_min(1)
