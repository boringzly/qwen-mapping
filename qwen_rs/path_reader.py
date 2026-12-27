"""Read classes from an initial or completed generated code with an optional classifier skip."""
import torch
from torch import nn

from .generated_reader import MapReader


ARMS = ("prior_skip", "map_skip", "map_only")


def build(arm):
    if arm not in ARMS:
        raise ValueError("Unknown map comparison")
    head = MapReader(False).to(memory_format=torch.channels_last)
    # The first two arms start exactly at the classifier, without a random correction.
    nn.init.zeros_(head.head[-2].weight)
    nn.init.zeros_(head.head[-2].bias)
    return head


def logits(arm, head, frozen):
    if arm not in ARMS:
        raise ValueError("Unknown map comparison")
    cls, initial, generated = (frozen[k] for k in ("cls", "initial", "generated"))
    n = len(cls)
    if (not n or cls.shape != (n,11,256,256) or initial.shape != (n,32,64,64)
            or generated.shape != initial.shape or any(x.requires_grad for x in (cls,initial,generated))):
        raise ValueError("Mismatched or trainable generator inputs")
    delta = head(initial if arm=="prior_skip" else generated)
    if delta.shape != cls.shape:
        raise ValueError("Wrong geometry")
    return delta if arm=="map_only" else cls+delta
