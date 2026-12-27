"""Training-only fine label supervision. Evaluation keeps the 11-channel decoder."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qwen_rs.landcover import remap


ARMS = ("hier_resume","hier_broad","hier_fine")
PARENT = tuple(map(int,remap(np.arange(31,dtype=np.uint8))))
GROUPS = tuple(tuple(i for i,v in enumerate(PARENT) if v==k) for k in range(11))
AUX = .30


class Hierarchy(nn.Module):
    """Attach a 31-way readout before the stride-four to stride-two upsampling."""
    def __init__(self,decoder):
        super().__init__()
        fine = decoder.backbone.core.fine
        if len(fine)!=4 or not isinstance(fine[2],nn.Conv2d) or fine[2].in_channels!=32:
            raise ValueError("Unexpected decoder")
        self.last = fine[2:]
        decoder.backbone.core.fine = fine[:2]
        self.decoder = decoder
        self.aux = nn.Conv2d(32,31,1)
        nn.init.zeros_(self.aux.weight)
        # Equal starting probability per broad class irrespective of its number of children.
        with torch.no_grad():
            self.aux.bias.copy_(torch.tensor([-math.log(len(GROUPS[p])) for p in PARENT]))

    def forward(self,x,z,q,s):
        features = self.decoder(x,z,q,s)
        scores = self.last(features)
        if self.training:
            return scores,self.aux(features)
        return scores


def aggregate(logits):
    """Logits for parent classes. Softmax of this output equals sums of child probabilities."""
    if logits.ndim!=4 or logits.size(1)!=31:
        raise ValueError("Expected codes 0 to 30")
    parts = []
    for ids in GROUPS:
        h = logits[:,ids[0]]
        for child in ids[1:]:
            h = torch.logaddexp(h,logits[:,child])
        parts.append(h)
    return torch.stack(parts,1)


def cell_loss(logits,y):
    """Average negative log probability over original valid pixels, including mixed cells."""
    if y.shape!=(len(logits),4*logits.size(-2),4*logits.size(-1)) or y.ndim!=3:
        raise ValueError("Different support")
    cells = F.pixel_unshuffle(y[:,None].long(),4)
    valid = cells!=255
    logp = logits.log_softmax(1)
    picked = logp.gather(1,cells.masked_fill(~valid,0))
    return -(picked*valid).sum()/valid.sum().clamp_min(1)


def auxiliary(arm,logits,broad,children):
    if arm not in ARMS or logits.size(1)!=31:
        raise ValueError("Unexpected auxiliary task")
    if arm=="hier_resume":
        return logits.sum()*0
    if arm=="hier_broad":
        return AUX*cell_loss(aggregate(logits),broad)
    return AUX*cell_loss(logits,children)
