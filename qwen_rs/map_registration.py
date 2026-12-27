"""Aligned FLUX map supervision. No spatial correction is applied during inference."""
import numpy as np
import torch
from torch.nn import functional as F

from .code_loss import BOUNDARY_WEIGHT, normalized
from .land_lines import narrow_regions
from .land_offsets import move_labels

ARMS = ("map_area","map_center","map_fine")
THIN_FACTOR = 2.


def targets(y,estimate,center):
    """Match the three-way valid intersection used by the frozen segmentation guide."""
    if y.dtype!=np.uint8 or y.shape!=(512,512) or not ((y<=10)|(y==255)).all():
        raise ValueError("Expected 512x512 training labels")
    if not estimate["accepted"]:
        return np.stack([y,y])
    dy,dx = estimate["offset"]
    cy,cx = center
    a = move_labels(y,(dy,dx))
    b = move_labels(y,(dy-cy,dx-cx))
    pair = np.stack([y,b])
    pair[:,(a==255)|(b==255)|(y==255)] = 255
    return pair


def weights(y):
    """Invalid cells never train. Prioritize mixed cells containing a narrow cross-section."""
    if y.ndim!=4 or y.shape[1:]!=(2,512,512) or not torch.equal(y[:,0]==255,y[:,1]==255):
        raise ValueError("Need matched target support")
    fields = F.pixel_unshuffle(y.float(),8).view(len(y),2,64,64,64)
    hi = fields.amax(2)
    valid = hi!=255
    mixed = hi!=fields.amin(2)
    regular = valid.float()*(1+(BOUNDARY_WEIGHT-1)*mixed.float())
    thin,_ = narrow_regions(y[:,1])
    detail = F.max_pool2d((thin & (y[:,1]>0)).float()[:,None],8)
    return (regular[:,:1],regular[:,1:],regular[:,1:]*(1+(THIN_FACTOR-1)*detail*mixed[:,1:]))


def loss(z,goal,weight):
    if z.shape!=goal.shape or z.shape[1:]!=(32,64,64) or weight.shape!=(len(z),1,64,64):
        raise ValueError("Misaligned FLUX grid")
    error = F.smooth_l1_loss(z,goal,reduction="none").mean(1,keepdim=True)
    return normalized(error,weight)
