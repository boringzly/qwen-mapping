"""Generate map codes with either original or SAM-conditioned class probabilities."""
import torch
from torch.nn import functional as F


# 2 x 2 fixed design. The original, unsharpened arm was already trained and sealed.
GUIDES = {"code_boundary": ("original", 1.), "original_sharp": ("original", .5),
          "center_soft": ("centered", 1.), "center_sharp": ("centered", .5)}


def condition(name, guides, anchors, latent, vision):
    source, temperature = GUIDES[name]
    scores = guides[source]
    n = len(scores)
    if (scores.shape != (n,11,256,256) or latent.shape != (n,32,64,64)
            or vision.shape != latent.shape or anchors.shape != (11,32)):
        raise ValueError("Mismatched semantic, color or image grid")
    probs = (scores if temperature == 1. else scores / temperature).softmax(1)
    # Use the same probabilities for the expected palette and subcell detail.
    base = F.conv2d(F.avg_pool2d(probs,4), anchors.T[:,:,None,None])
    patch = torch.cat((F.pixel_unshuffle(probs,4), latent / 3, vision), 1)
    return base, patch.contiguous(memory_format=torch.channels_last)
