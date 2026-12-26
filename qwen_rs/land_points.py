"""Residual classification at native pixel centers over a frozen land map."""
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("context_only", "native_rgb", "uncertain_rgb")
POINTS = 8192


class PointHead(nn.Module):
    """Use the center logits, local context and optional native RGB contrasts."""
    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown point feature set")
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(31,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,11))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        if features.ndim!=3 or features.shape[2]!=31:
            raise ValueError("Expected point features [batch, points, 31]")
        if self.mode=="context_only":
            features = torch.cat((features[:,:,:22],torch.zeros_like(features[:,:,22:])),dim=2)
        return features[:,:,:11]+self.net(features)


def grids(logits, image):
    """Match the no-refinement interpolation exactly. Omit padded pixels from means."""
    b,c,h,w = logits.shape
    if c!=11 or image.shape!=(b,3,2*h,2*w):
        raise ValueError("Expected aligned stride-two logits and RGB")
    def up(x):
        return F.interpolate(x,scale_factor=2,mode="bilinear",align_corners=False)
    def avg(x,k):
        return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
    z = up(logits)
    return z,z-up(avg(logits,3)),image,image-avg(image,3),image-avg(image,9)


def sample_indices(z, generator, count=POINTS):
    """One uniform set and one half-uniform, half-low-margin set. No label input."""
    if count<=0 or count%2:
        raise ValueError("Expected a positive even point count")
    b,_,h,w = z.shape
    pool = torch.randint(h*w,(b,count*3),generator=generator,device=z.device)
    uniform, candidates = pool[:,:count],pool[:,count:]
    prob = gather(z,candidates).softmax(-1)
    best = prob.topk(2,dim=2).values
    margin = best[:,:,0]-best[:,:,1]
    selected = margin.topk(count//2,dim=1,largest=False).indices
    return uniform,torch.cat((uniform[:,:count//2],candidates.gather(1,selected)),dim=1)


def gather(grid, ids):
    return grid.flatten(2).gather(2,ids[:,None].expand(-1,grid.shape[1],-1)).transpose(1,2)


def features(inputs,ids):
    return torch.cat([gather(x,ids) for x in inputs],dim=2)


def objective(pred, labels):
    if labels.shape!=pred.shape[:2] or pred.shape[-1]!=11:
        raise ValueError("Incompatible point labels")
    weights = pred.new_tensor([.6,1.,1.,1.3,1.4,1.2,2.2,1.8,1.5,1.1,1.3])
    ce = F.cross_entropy(pred.reshape(-1,11),labels.long().reshape(-1),weight=weights,
                         ignore_index=255,reduction="sum")
    return ce/(labels!=255).sum().clamp_min(1)


@torch.no_grad()
def classify(nets,inputs,chunk=16384):
    b,_,h,w=inputs[0].shape
    if b!=1 or chunk<1:
        raise ValueError("Expected one complete tile")
    maps = {name:torch.empty(h*w,dtype=torch.uint8,device=inputs[0].device) for name in nets}
    for ids in torch.arange(h*w,device=inputs[0].device).split(chunk):
        points=features(inputs,ids[None])
        for name,net in nets.items():
            scores=net(points)
            if not torch.isfinite(scores).all():
                raise ValueError("Point decoder returned nonfinite scores")
            maps[name][ids]=scores[0].argmax(-1).byte()
    return {name:z.view(h,w).cpu().numpy() for name,z in maps.items()}
