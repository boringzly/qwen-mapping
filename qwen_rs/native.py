"""Local features from the original RGB grid plus instruction-conditioned global features."""
import torch
from torch import nn
from torch.nn import functional as F

from .diagnostics import boundaries


def resize(x, size):
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def block(channels, stride=1):
    return nn.Sequential(nn.Conv2d(channels, 24, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(6, 24), nn.GELU())


class NativeFusion(nn.Module):
    """One shared local encoder. Keep each RGB subpixel, including odd right/bottom edges."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), block(12))
        self.context = nn.Sequential(block(24, 2), block(24))
        self.temporal = nn.Sequential(nn.Conv2d(48, 24, 1), nn.GroupNorm(6, 24), nn.GELU())
        self.global_map = nn.Conv2d(64, 24, 1)
        self.query = nn.Conv2d(16, 24, 1)
        self.gate = nn.Conv2d(24, 24, 1)
        self.mix = block(48)
        self.readout = nn.ModuleDict({task: nn.Conv2d(24, 5 if task == "detect" else 4, 1)
                                      for task in ("segment", "change", "detect")})
        for layer in self.readout.values():
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def local_features(self, native):
        h, w = native.shape[-2:]
        rgb = native.float()/127.5 - 1
        fine = self.stem(F.pad(rgb, (0, w % 2, 0, h % 2), mode="replicate"))
        return fine + resize(self.context(fine), fine.shape[-2:])

    def forward(self, native, global_map, decoded, task, return_features=False, align=None, correction=None,
                return_source=False, pair_align=None, return_stem=False):
        local = self.local_features(native)
        stem = local
        source = local
        if correction is not None:
            local = local + correction
        if task == "change":
            a, b = local.chunk(2)
            source = (a-b).abs() if pair_align is None else pair_align(a, b)
            local = self.temporal(torch.cat([source, (a+b)*.5], dim=1))
            if align is not None:
                local = local + align(a, b)
        # Broadcast a single shared image across different category queries.
        grid = local.shape[-2:]
        guide = resize(self.global_map(global_map), grid) + resize(self.query(decoded), grid)
        guided = local * (1 + self.gate(guide).tanh())
        features = self.mix(torch.cat([guided, guide], dim=1))
        z = self.readout[task](features)
        if task == "detect":
            # Preserve heatmap cell offsets and normalized extents of old checkpoints.
            residual = resize(z, decoded.shape[-2:])
        else:
            h, w = native.shape[-2:]
            residual = F.pixel_shuffle(z, 2)[..., :h, :w]
        if return_stem:
            return residual, features, source, stem
        if return_source:
            return residual, features, source
        return (residual, features) if return_features else residual


class SpectralFusion(nn.Module):
    """Optional NIR residuals. The 8-bit red/NIR contrast is not calibrated reflectance."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.PixelUnshuffle(2), block(8), block(24))
        self.local = nn.Conv2d(24, 24, 1)
        self.grid = nn.Conv2d(24, 64, 1)
        self.gate = nn.Conv2d(64, 64, 1)
        for layer in (self.local, self.grid):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, native, nir, query):
        if nir.dtype != torch.uint8 or nir.shape != native[:, :1].shape or len(native) != 1:
            raise ValueError("Expected one aligned uint8 NIR image of shape 1x1xHxW")
        h, w = native.shape[-2:]
        red, band = native[:, :1].float(), nir.float()
        contrast = (band-red)/(band+red).clamp_min(1.)
        x = torch.cat((band/127.5 - 1, contrast), dim=1)
        x = self.encoder(F.pad(x, (0, w % 2, 0, h % 2), mode="replicate"))
        grid = self.grid(F.adaptive_avg_pool2d(x, query.shape[-2:]))
        return query + grid * self.gate(query).sigmoid(), self.local(x)


class TemporalAlign(nn.Module):
    """Bidirectional correspondence at native stride 4, retaining the original unaligned signal."""
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(24, 8, 1, bias=False)
        self.mix = block(17)
        self.delta = nn.Conv2d(24, 24, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    @staticmethod
    def match(q):
        n, c, h, w = q.shape
        other = F.unfold(q.flip(0), 3, padding=1).view(n, c, 9, h, w)
        valid = F.unfold(q.new_ones(1, 1, h, w), 3, padding=1).view(1, 9, h, w).bool()
        similarity = (q.unsqueeze(2) * other).sum(1)
        weight = (similarity*10).masked_fill(~valid, -torch.inf).softmax(1)
        aligned = (weight[:, None] * other).sum(2)
        return (q-aligned).abs().mean(0, keepdim=True), weight[:, 4:5].mean(0, keepdim=True)

    def forward(self, a, b):
        source = F.avg_pool2d(torch.cat((a, b)), 2, ceil_mode=True)
        q = F.normalize(self.project(source), dim=1, eps=1e-5)
        diff, center = self.match(q)
        raw = (q[:1] - q[1:]).abs()
        delta = self.delta(self.mix(torch.cat((raw, diff, center), 1)))
        return resize(delta, a.shape[-2:])


class MaskRefine(nn.Module):
    """Shared local context, separate zero-initialized subpixel corrections for the two masks."""
    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv2d(24, 12, 1, bias=False)
        self.mix = nn.Sequential(nn.Conv2d(39, 24, 1, bias=False), nn.GroupNorm(6, 24), nn.GELU(),
                                 nn.Conv2d(24, 24, 3, padding=2, dilation=2, groups=24, bias=False),
                                 nn.GroupNorm(6, 24), nn.GELU())
        self.delta = nn.ModuleDict({k:nn.Conv2d(24, 4, 1) for k in ("segment","change")})
        for head in self.delta.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, features, logits, task):
        h,w = logits.shape[-2:]
        x = self.reduce(features)
        detail = x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
        context = resize(F.avg_pool2d(x, 4, 4, ceil_mode=True), x.shape[-2:])
        # The previous mask is a cue, not a gate. A missed patch can still receive a correction.
        prior = resize(logits.detach().sigmoid(), x.shape[-2:])
        peak = F.max_pool2d(prior, 3, 1, 1)
        spread = peak + F.max_pool2d(-prior, 3, 1, 1)
        z = self.mix(torch.cat((x,detail,context,prior,peak,spread),1))
        return logits + F.pixel_shuffle(self.delta[task](z),2)[..., :h, :w]


class ContourRefine(nn.Module):
    """Predict a boundary and a gated pixel correction from instruction-conditioned features."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(block(49), block(24))
        self.edge = nn.Conv2d(24, 4, 1)
        self.delta = nn.Conv2d(24, 4, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, features, logits):
        h, w = logits.shape[-2:]
        high = features - F.avg_pool2d(features, 3, 1, 1, count_include_pad=False)
        coarse = resize(logits.detach().sigmoid(), features.shape[-2:])
        hidden = self.encode(torch.cat((features, high, coarse), 1))
        edge = F.pixel_shuffle(self.edge(hidden), 2)[..., :h, :w]
        correction = F.pixel_shuffle(self.delta(hidden), 2)[..., :h, :w]
        return logits + edge.sigmoid()*correction, edge


def contour_loss(logits, target):
    """Balance thin contours without treating image borders or ignored pixels as transitions."""
    valid = target >= 0
    gold = boundaries(target[0, 0] > 0, valid[0, 0])[None, None].float()
    weight = (valid.sum() / gold.sum().clamp_min(1)).clamp(1, 12)
    bce = F.binary_cross_entropy_with_logits(logits, gold, reduction="none", pos_weight=weight)
    probability = logits.sigmoid()*valid
    dice = 1 - (2*(probability*gold).sum()+1)/(probability.sum()+gold.sum()+1)
    return (bce*valid).sum()/valid.sum().clamp_min(1) + dice*(gold.sum() > 0)


class AdaptiveFusion(nn.Module):
    """A dynamic 1x1 filter for each instruction plus a spatial term for each task."""
    def __init__(self, width):
        super().__init__()
        self.instruction = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU(),
                                         nn.Linear(48, 25))
        self.spatial = nn.ModuleDict({k: nn.Conv2d(25, 1, 1) for k in ("segment", "change", "detect")})
        for layer in [self.instruction[-1], *self.spatial.values()]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features, language, global_logits, task):
        # Compute at local stride, before reading any labels. Zero logits preserve the previous sum.
        weights = self.instruction(language)[:, :, None, None]
        query = (features * weights[:, :24]).sum(1, keepdim=True) / (24 ** .5) + weights[:, 24:]
        confidence = resize(global_logits[:, :1], features.shape[-2:]).sigmoid()
        spatial = self.spatial[task](torch.cat((features, confidence), 1))
        return 2 * (query + spatial).sigmoid()


class SmallHead(nn.Module):
    """Predict centers and extents on the original stride-2 grid, with a detached coarse prior."""
    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(block(29), block(24), nn.Conv2d(24, 5, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, features, coarse, size):
        h, w = size
        prior = resize(coarse.detach(), features.shape[-2:])
        area = prior[:, 3:].sigmoid().prod(1, keepdim=True) * (h*w)
        heat = prior[:, :1] - 1.0 - 2 * (area / 1024).clamp_min(1).log()
        # Offsets are cell-relative, so never interpolate them as a new target.
        extents = prior[:, 3:].clamp(-8, -1)
        init = torch.cat((heat, torch.zeros_like(extents), extents), 1)
        return init + self.refine(torch.cat((features, prior.tanh()), 1))


def focus_loss(logits, target, task):
    """Valid-only narrow boundary band or positive small-change pixels plus their surroundings."""
    valid = target >= 0
    gold = target > 0
    if task == "segment":
        band = boundaries(gold[0, 0], valid[0, 0])[None, None]
    else:
        band = gold & (100*gold.sum() <= valid.sum())
    near = (F.max_pool2d(band.float(), 5, 1, 2) > 0) & valid
    loss = F.binary_cross_entropy_with_logits(logits, gold.float(), reduction="none")
    return (loss * near).sum() / near.sum().clamp_min(1)
