"""Recover class maps from frozen, registered FLUX.2 label codes."""
import torch
from .generated_reader import MapReader, valid_cells


SOURCES = {"decode_area": "map_area", "decode_center": "map_center",
           "decode_fine": "map_fine", "decode_paired": "map_center"}
ARMS = tuple(SOURCES)


def build(arm):
    if arm not in SOURCES:
        raise ValueError("Unknown registered reader")
    return MapReader(False).to(memory_format=torch.channels_last)


def supervision(y, histogram):
    """Both alignments must have the same annotation support, including cell exclusions."""
    if (y.ndim != 4 or y.shape[1:] != (2, 512, 512) or y.dtype != torch.uint8
            or not len(y) or ((y > 10) & (y != 255)).any()
            or not torch.equal(y[:, 0] == 255, y[:, 1] == 255)):
        raise ValueError("Expected two aligned training maps with matched support")
    return tuple(valid_cells(histogram(labels)) for labels in y.unbind(1))


def codes(anchor, patch, generators):
    """Neither labels nor the selected training geometry enter prediction."""
    if set(generators) != set(SOURCES.values()) or any(h.training for h in generators.values()):
        raise ValueError("Expected three frozen generators")
    with torch.no_grad():
        result = {k: anchor + h(patch) for k, h in generators.items()}
        if any(z.shape != (len(anchor), 32, 64, 64) or not torch.isfinite(z).all()
               for z in result.values()):
            raise ValueError("Invalid generated map codes")
        return result


def reader_loss(arm, head, predicted, labels, hist, objective):
    """For paired training only, expose the same reader to a second, clean target code."""
    x = predicted[SOURCES[arm]]
    if (labels.shape != (len(x), 2, *x.shape[1:]) or labels.requires_grad or x.requires_grad
            or not head.training or len(hist) != 2):
        raise ValueError("Need detached map codes and paired supervision")
    y = hist[int(arm != "decode_area")]
    if arm != "decode_paired":
        return objective(head(x), y)
    # One forward pass so that batch normalization sees both kinds of inputs together.
    generated, clean = head(torch.cat((x, labels[:, 1].float()), 0)).chunk(2)
    return (objective(generated, y) + objective(clean, y)) * .5
