"""Read explicit class logits from a generated FLUX.2 map grid, without decoding through RGB."""
import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("read_label", "read_generated", "read_neighbors")


def exchange(features):
    """Retain 32 central channels and read 8 channels from each adjacent cell. No wrap."""
    if features.ndim != 4 or features.shape[1] != 96:
        raise ValueError("Expected 96 features")
    h, w = features.shape[-2:]
    cells = [features[:, :32]]
    for i, channel in zip((0, 1, 2, 3, 5, 6, 7, 8), features[:, 32:].chunk(8, 1)):
        y, x = divmod(i, 3)
        cells.append(F.pad(channel, (1, 1, 1, 1))[:, :, y:y+h, x:x+w])
    return torch.cat(cells, 1)


class MapReader(nn.Module):
    """The exact same parameters can process isolated cells or exchange neighboring evidence."""
    def __init__(self, neighbors):
        super().__init__()
        self.neighbors = neighbors
        self.project = nn.Sequential(nn.BatchNorm2d(32, affine=False), nn.Conv2d(32, 96, 1, bias=False),
                                     nn.BatchNorm2d(96), nn.SiLU())
        self.head = nn.Sequential(nn.Conv2d(96, 96, 1, bias=False), nn.BatchNorm2d(96), nn.SiLU(),
                                  nn.Conv2d(96, 11*16, 1), nn.PixelShuffle(4))

    def forward(self, latent):
        if latent.ndim != 4 or latent.shape[1:] != (32, 64, 64):
            raise ValueError("Expected a 32-channel map code on the original 64x64 grid")
        x = self.project(latent.contiguous(memory_format=torch.channels_last))
        return self.head(exchange(x) if self.neighbors else x)


def training_input(arm, generated, target):
    if arm not in ARMS or generated.shape != target.shape or generated.requires_grad or target.requires_grad:
        raise ValueError("Need matched frozen codes")
    return target if arm == "read_label" else generated


def valid_cells(hist):
    """Do not teach a missing annotation as black background."""
    if hist.ndim != 4 or hist.shape[1:] != (11, 256, 256):
        raise ValueError("Wrong class map")
    valid = F.avg_pool2d(hist.sum(1, keepdim=True), 4) == 1
    return hist * F.interpolate(valid.float(), scale_factor=4, mode="nearest")
