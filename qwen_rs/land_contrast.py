"""Training losses for narrow land cover without adding a uniform road preference."""
import torch
from torch.nn import functional as F

from qwen_rs.land_lines import THIN_WEIGHT, objective


ARMS = ("line_mass","line_pair")


def mass_weights(y,regions):
    """Use the original spatial emphasis while preserving the sum for each class."""
    if y.ndim!=3 or y.dtype not in (torch.int64,torch.uint8) or len(regions)!=2:
        raise ValueError("Expected labels, narrow mask and surrounding mask")
    valid = y!=255
    n = valid.sum().float()
    multiplier = valid.float()
    for region in regions:
        if region.shape!=valid.shape or region.dtype!=torch.bool:
            raise ValueError("Wrong region")
        marked = region & valid
        multiplier = multiplier + marked*(.5*THIN_WEIGHT*n/marked.sum().clamp_min(1))
    ids = y.masked_fill(~valid,0).long()
    count = torch.bincount(ids[valid],minlength=11)
    sums = torch.bincount(ids.flatten(),weights=multiplier.double().flatten(),minlength=11)
    if len(count)!=11:
        raise ValueError("Invalid class")
    return multiplier*(count/sums.clamp_min(1)).float()[ids]


def pair_loss(logits,y,thin):
    """For adjacent unequal labels, rank their relative odds on each side of the edge."""
    if y.ndim!=3 or logits.shape!=(len(y),11,*y.shape[1:]) or thin.shape!=y.shape or thin.dtype!=torch.bool:
        raise ValueError("Inconsistent grids")
    z = logits.permute(0,2,3,1)
    penalties = []
    for axis in (1,2):
        a,t = y.transpose(axis,2),thin.transpose(axis,2)
        i,j = a[:,:,:-1],a[:,:,1:]
        keep = (i!=255) & (j!=255) & (i!=j) & (t[:,:,:-1] | t[:,:,1:])
        batch,row,col = torch.where(keep)
        v = z.transpose(axis,2)
        at_i,at_j = v[batch,row,col],v[batch,row,col+1]
        labels = torch.stack([i[keep],j[keep]],1).long()
        first,second = (at_i-at_j).gather(1,labels).unbind(1)
        penalties.append(F.softplus(second-first))
    values = torch.cat(penalties)
    return values.sum()/max(values.numel(),1)


def loss(arm,logits,y,regions):
    if arm=="line_pair":
        return objective(logits,y)+THIN_WEIGHT*pair_loss(logits,y,regions[0])
    if arm!="line_mass":
        raise ValueError("Unknown contrast")
    factors = mass_weights(y,regions)
    weights = logits.new_tensor([.6,1.,1.,1.3,1.4,1.2,2.2,1.8,1.5,1.1,1.3])
    ce = F.cross_entropy(logits,y.long(),weight=weights,ignore_index=255,reduction="none")
    return (ce*factors).sum()/(y!=255).sum().clamp_min(1)
