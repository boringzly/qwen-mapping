"""Shared Qwen features, learned instruction router and spatial heads."""
import torch
from torch import nn
from torch.nn import functional as F

from pixels import decoder, objective
from . import detection

TASKS = ("segment", "change", "detect")


def conv(in_dim, out_dim):
    return nn.Sequential(nn.Conv2d(in_dim, out_dim, 1), nn.GroupNorm(8, out_dim), nn.GELU())


class Interpreter(nn.Module):
    @property
    def device(self):
        return next(self.parameters()).device

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        d = backbone.text_width
        self.router = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(TASKS)))
        self.vision = conv(backbone.vision_width, 64)
        self.spatial = conv(d, 64)
        self.temporal = conv(128, 64)
        self.condition = nn.Sequential(nn.LayerNorm(d*2), nn.Linear(d*2, 128))
        self.heads = nn.ModuleDict({name: decoder(64) for name in TASKS[:2]})
        detector = decoder(64)
        detector[-1] = nn.Conv2d(16, 5, 1)
        with torch.no_grad():
            detector[-1].bias.copy_(torch.tensor([-3., 0., 0., -2., -2.]))
        self.heads["detect"] = detector

    def forward(self, images, prompt, supervise=None):
        if not 1 <= len(images) <= 2:
            raise ValueError("Supply one RGB image or a co-registered pair")
        language, context, tokens, patches = self.backbone(images, prompt)
        logits = self.router(language)
        # Only training uses the labelled head. Prediction never receives a task ID.
        name = supervise if supervise is not None else TASKS[logits.argmax(-1).item()]
        if (name == "change") != (len(images) == 2):
            return {"task": name, "route": logits, "output": None}
        detail = self.vision(patches)
        x = detail + F.interpolate(self.spatial(tokens), detail.shape[-2:],
                                   mode="bilinear", align_corners=False)
        if name == "change":
            a, b = x.chunk(2)
            x = self.temporal(torch.cat([(a-b).abs(), (a+b)*.5], 1))
        # Instruction and multimodal context modulate every output channel.
        gain, shift = self.condition(torch.cat([language, context], -1)).chunk(2, dim=-1)
        x = x * (1 + gain.tanh()[:, :, None, None]) + shift[:, :, None, None]
        return {"task": name, "route": logits, "output": self.heads[name](x)}

    @staticmethod
    def losses(pred, target, size, pos_weight=1., iou_weight=0., center_weight=1.):
        name, z = pred["task"], pred["output"]
        if z is None:
            raise ValueError("Number of images incompatible with supervised task")
        label = torch.tensor([TASKS.index(name)], device=z.device)
        routing = F.cross_entropy(pred["route"], label)
        if name == "detect":
            spatial = detection.loss(z, target, size, iou_weight, center_weight)
        else:
            z = F.interpolate(z, size[::-1], mode="bilinear", align_corners=False)
            target = target.to(z.device)
            valid = target >= 0
            # The microbatch contains one query. Exclude NoData from both BCE and Dice.
            spatial = objective(z[valid].view(1, 1, 1, -1), target[valid].view(1, 1, 1, -1),
                                pos_weight=pos_weight)
        return routing, spatial


def decode(pred, size, threshold=.3):
    z = pred["output"]
    if z is None:
        raise ValueError("The instruction and image count disagree. Change detection requires "
                         "two aligned images. Segmentation and detection require one.")
    if pred["task"] == "detect":
        return detection.decode(z, size, threshold)
    return F.interpolate(z, size[::-1], mode="bilinear", align_corners=False)[0, 0] >= 0
