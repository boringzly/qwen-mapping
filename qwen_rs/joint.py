"""Joint land-cover supervision and native RGB mask residuals. No target enters a decoder."""
import torch
from torch import nn
from torch.nn import functional as F

from .landcover import LABELS
from .native import block, resize


def down(x):
    return F.avg_pool2d(x, 2, 2, ceil_mode=True, count_include_pad=False)


class LandAux(nn.Module):
    """A single scene map from the shared ViT patches and pre-prompt RGB features."""
    def __init__(self):
        super().__init__()
        self.visual = nn.Conv2d(64, 24, 1)
        self.head = nn.Sequential(block(48), block(24), nn.Conv2d(24, len(LABELS), 1))

    def forward(self, detail, local):
        fine = down(local)
        return self.head(torch.cat((fine, resize(self.visual(detail), fine.shape[-2:])), 1))


def land_loss(logits, target):
    """Soft class proportions per native 4x4 cell. Unlabelled pixels carry zero mass."""
    z = logits.float()
    h,w = target.shape[-2:]
    if target.shape[:2]!=(1,1) or z.shape!=(1,len(LABELS),(h+3)//4,(w+3)//4):
        raise ValueError("Mismatched land raster grid")
    classes = torch.arange(len(LABELS),device=z.device)[None,:,None,None]
    masses = F.avg_pool2d((target.to(z.device)==classes).float(),4,4,ceil_mode=True,divisor_override=1)
    totals = masses.sum((2,3),keepdim=True)
    weights = (totals.sum()/totals.clamp_min(1)).sqrt().clamp_max(4)
    weighted = masses*weights
    return -(weighted*z.log_softmax(1)).sum()/weighted.sum().clamp_min(1)


def zero_head(channels):
    out = nn.Conv2d(channels, 4, 1)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return out


class EdgeDecoder(nn.Module):
    """Combine horizontal/vertical structure with local features and the coarse mask."""
    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv2d(24, 12, 1)
        self.along_x = nn.Conv2d(12,12,(1,9),padding=(0,4),groups=12)
        self.along_y = nn.Conv2d(12,12,(9,1),padding=(4,0),groups=12)
        self.mix = block(12*4+1)
        self.edge = nn.Conv2d(24,4,1)
        self.delta = zero_head(24)

    def forward(self, features, mask):
        h,w = mask.shape[-2:]
        f = self.reduce(features)
        high = f-F.avg_pool2d(f,3,1,1,count_include_pad=False)
        prior = resize(mask.detach().sigmoid(), f.shape[-2:])
        z = self.mix(torch.cat((f,high,self.along_x(f),self.along_y(f),prior),1))
        edge = self.edge(z)
        # Keep a gradient path for missed thin regions even far from a predicted edge.
        diff = self.delta(z)*(.5+edge.sigmoid())
        return mask+F.pixel_shuffle(diff,2)[...,:h,:w], F.pixel_shuffle(edge,2)[...,:h,:w]


class ChangeDecoder(nn.Module):
    """Retain the early two-date absolute difference before temporal projection."""
    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv2d(24,12,1)
        self.context = nn.Sequential(block(48), block(24))
        self.support = nn.Conv2d(24,1,1)
        self.mix = block(24+12+24+1)
        self.delta = zero_head(24)

    def forward(self, features, difference, mask):
        h,w = mask.shape[-2:]
        fine = self.reduce(difference)
        # Mean and peak evidence at stride 8. Max pooling keeps a small isolated signal.
        context = self.context(torch.cat((down(down(features)),
                    F.max_pool2d(difference,4,4,ceil_mode=True)),1))
        evidence = self.support(context)
        grid = features.shape[-2:]
        z = self.mix(torch.cat((features,fine,resize(context,grid),
                                resize(evidence.sigmoid(),grid)),1))
        return mask+F.pixel_shuffle(self.delta(z),2)[...,:h,:w], evidence


def support_loss(logits, target):
    """Train occupied cells even when only one pixel changed. Ignore partially known negatives."""
    target = target.to(logits.device)
    def any_cell(x):
        return F.max_pool2d(x.float(),8,8,ceil_mode=True)>0
    positive = any_cell(target>0)
    negative = ~positive & ~any_cell(target<0)
    if logits.shape!=positive.shape:
        raise ValueError("Mismatched change grid")
    z = logits.float()
    def mean(values,mask):
        return (values*mask).sum()/mask.sum().clamp_min(1)
    # Every occupied cell counts once, irrespective of changed area.
    a = mean(F.softplus(-z),positive)
    b = mean(F.softplus(z),negative)
    return (a+b)/(positive.any().float()+negative.any().float()).clamp_min(1)
