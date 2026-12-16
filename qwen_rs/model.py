"""Shared Qwen features, learned instruction router and spatial heads."""
import torch
from torch import nn
from torch.nn import functional as F

from pixels import decoder, objective
from . import detection

TASKS = ("segment", "change", "detect")


def conv(in_dim, out_dim):
    return nn.Sequential(nn.Conv2d(in_dim, out_dim, 1), nn.GroupNorm(8, out_dim), nn.GELU())


class SpatialPyramid(nn.Module):
    """Top-down fusion at strides 64, 32 and 16 with learned per-pixel scale weights."""
    def __init__(self):
        super().__init__()
        def refine():
            return nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False),
                                 nn.GroupNorm(8, 64), nn.GELU())
        self.coarse = refine()
        self.middle = refine()
        self.fine = refine()
        self.gate = nn.Conv2d(3*64, 3, 1)
        self.mix = nn.Conv2d(64, 64, 1)
        self.scale = nn.Parameter(torch.full((1, 64, 1, 1), .1))

    def forward(self, detail, tokens):
        def resize(x, ref):
            return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        # One set of token maps per request. The single-image detail broadcasts over both prompts.
        coarse = self.coarse(F.avg_pool2d(tokens, 2, ceil_mode=True))
        middle = self.middle(tokens + resize(coarse, tokens))
        mid_up = resize(middle, detail)
        fine = self.fine(detail + mid_up)
        levels = [fine, mid_up, resize(coarse, detail)]
        weights = self.gate(torch.cat(levels, dim=1)).softmax(1)
        fused = sum(m * w for m, w in zip(levels, weights.chunk(3, 1)))
        return detail + resize(tokens, detail) + self.scale * self.mix(fused)


def pair_ranking(first, second, target, other, size):
    """At exclusive foreground pixels or centers prefer the matching instruction."""
    a, b = first["output"], second["output"]
    if first["task"] == "detect":
        def positives(boxes):
            return detection.encode(boxes, size, a.shape[-2:], a.device)[0].eq(1)
        left, right = positives(target), positives(other)
        a, b = a[0, 0], b[0, 0]
        pos, neg = left & ~right, right & ~left
    else:
        a, b = F.interpolate(torch.cat([a, b]), size[::-1], mode="bilinear", align_corners=False).chunk(2)
        left, right = target.to(a.device), other.to(a.device)
        pos, neg = (left > 0) & (right == 0), (right > 0) & (left == 0)
    # Average within a class first, so a large class cannot overwhelm the small one.
    diff = a - b
    def penalty(delta, mask):
        return (F.softplus(-delta) * mask).sum() / mask.sum().clamp_min(1)
    return (penalty(diff, pos) + penalty(-diff, neg)) * .5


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
        self.pyramid = SpatialPyramid() if backbone.multiscale else None

    def forward(self, images, prompt, supervise=None, paired_prompt=None):
        if not 1 <= len(images) <= 2:
            raise ValueError("Supply one RGB image or a co-registered pair")
        if paired_prompt is not None and supervise not in ("segment", "detect"):
            raise ValueError("Paired queries are only for supervised single-image tasks")
        language, context, tokens, patches = self.backbone(images, prompt, paired_prompt)
        logits = self.router(language)
        # Only training uses the labelled head. Prediction never receives a task ID.
        name = supervise if supervise is not None else TASKS[logits.argmax(-1).item()]
        if (name == "change") != (len(images) == 2):
            return {"task": name, "route": logits, "output": None}
        detail = self.vision(patches)
        tokens = self.spatial(tokens)
        if self.pyramid is not None:
            x = self.pyramid(detail, tokens)
        else:
            x = detail + F.interpolate(tokens, detail.shape[-2:], mode="bilinear", align_corners=False)
        if name == "change":
            a, b = x.chunk(2)
            x = self.temporal(torch.cat([(a-b).abs(), (a+b)*.5], 1))
        # Instruction and multimodal context modulate every output channel.
        gain, shift = self.condition(torch.cat([language, context], -1)).chunk(2, dim=-1)
        x = x * (1 + gain.tanh()[:, :, None, None]) + shift[:, :, None, None]
        out = self.heads[name](x)
        result = {"task": name, "route": logits[:1], "output": out[:1]}
        if paired_prompt is not None:
            result["paired"] = {"task": name, "route": logits[1:], "output": out[1:]}
        return result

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
