"""Optional native-grid branches. All three preserve the parent outputs at initialization."""
import torch
from torch import nn
from torch.nn import functional as F

from .joint import down, zero_head
from .native import block, resize


class PromptEdge(nn.Module):
    """Mix local, elongated and wider boundary filters separately for each instruction."""
    def __init__(self, width):
        super().__init__()
        self.prompt = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU(),
                                    nn.Linear(48, 4 + 24 + 1))
        self.reduce = nn.Conv2d(24, 12, 1)
        self.filters = nn.ModuleList([
            nn.Conv2d(12, 12, shape, padding=padding, groups=12, dilation=dilation)
            for shape, padding, dilation in [(3, 1, 1), ((1, 9), (0, 4), 1),
                                             ((9, 1), (4, 0), 1), (3, 2, 2)]])
        self.mix = block(12 * 3 + 2)
        self.edge = nn.Conv2d(24, 4, 1)
        self.delta = zero_head(24)

    def forward(self, features, mask, language):
        h, w = mask.shape[-2:]
        weights, scale, bias, strength = self.prompt(language).split([4, 12, 12, 1], dim=1)
        weights = weights.softmax(1)
        f = self.reduce(features) * (1 + scale.tanh()[:, :, None, None]) + bias[:, :, None, None]
        direction = sum(layer(f) * weights[:, i:i+1, None, None]
                        for i, layer in enumerate(self.filters))
        detail = f - F.avg_pool2d(f, 3, 1, 1, count_include_pad=False)
        prior = resize(mask.detach().sigmoid(), f.shape[-2:])
        band = F.max_pool2d(prior, 3, 1, 1) + F.max_pool2d(-prior, 3, 1, 1)
        x = self.mix(torch.cat((f, direction, detail, prior, band), 1))
        contour = self.edge(x)
        gate = strength[:, :, None, None].sigmoid() * (.15 + .85 * contour.sigmoid())
        delta = F.pixel_shuffle(gate * self.delta(x), 2)[..., :h, :w]
        return mask + delta, F.pixel_shuffle(contour, 2)[..., :h, :w]


class HiresDecoder(nn.Module):
    """Fuse Qwen context with native stride 8, 4 and 2, retaining local peaks."""
    def __init__(self):
        super().__init__()
        self.context = nn.Conv2d(64, 24, 1)
        self.coarse = block(72)
        self.mid = block(48)
        self.fine = block(24 * 3 + 1)
        self.head = nn.ModuleDict({task: zero_head(24) for task in ("segment", "change")})

    def forward(self, features, global_map, mask, task):
        h, w = mask.shape[-2:]
        mid = down(features)
        low = down(mid)
        peak = F.max_pool2d(features, 4, 4, ceil_mode=True)
        context = resize(self.context(global_map), low.shape[-2:])
        low = self.coarse(torch.cat((low, peak, context), 1))
        mid = self.mid(torch.cat((mid, resize(low, mid.shape[-2:])), 1))
        size = features.shape[-2:]
        detail = features - F.avg_pool2d(features, 3, 1, 1, count_include_pad=False)
        prior = resize(mask.detach().sigmoid(), size)
        x = self.fine(torch.cat((features, detail, resize(mid, size), prior), 1))
        return mask + F.pixel_shuffle(self.head[task](x), 2)[..., :h, :w]


class PairAlign(nn.Module):
    """Bidirectional local matching and confidence-limited warping, with a raw bypass."""
    def __init__(self):
        super().__init__()
        self.descriptor = nn.Conv2d(24, 12, 1, bias=False)
        self.blend = nn.Conv2d(24, 24, 1)
        nn.init.zeros_(self.blend.weight)
        nn.init.zeros_(self.blend.bias)

    @staticmethod
    def offsets(q):
        # The 3x3 neighbourhood is on the stride-4 grid. Exclude padded candidates.
        n, c, h, w = q.shape
        neighbours = F.unfold(q.flip(0), 3, padding=1).reshape(n, c, 9, h, w)
        valid = F.unfold(q.new_ones(1, 1, h, w), 3, padding=1).reshape(1, 9, h, w) > 0
        sim = (neighbours * q[:, :, None]).sum(1).masked_fill(~valid, -torch.inf)
        weight = (sim * 16).softmax(1)
        axis = q.new_tensor([-1., 0., 1.])
        shift = torch.stack((axis.repeat(3), axis.repeat_interleave(3)))
        flow = torch.einsum("nkhw,ck->nchw", weight, shift)
        # Flat areas and a best match at the original location need no motion.
        gain = (sim.amax(1, keepdim=True) - sim[:, 4:5]).clamp(0, .25) * 4
        return flow, gain * weight.amax(1, keepdim=True)

    @staticmethod
    def warp(src, flow):
        h, w = src.shape[-2:]
        y = (torch.arange(h, device=src.device, dtype=src.dtype) + .5) * (2 / h) - 1
        x = (torch.arange(w, device=src.device, dtype=src.dtype) + .5) * (2 / w) - 1
        grid = torch.stack((x[None, :] + flow[:, 0] * (2 / w),
                            y[:, None] + flow[:, 1] * (2 / h)), -1)
        return F.grid_sample(src, grid, align_corners=False, padding_mode="border")

    def forward(self, a, b):
        pair = torch.cat((a, b), 0)
        q = F.normalize(self.descriptor(down(pair)), dim=1, eps=1e-5)
        flow, confidence = self.offsets(q)
        reverse = self.warp(flow.flip(0), flow)
        confidence = confidence * (-(flow + reverse).square().sum(1, keepdim=True)).exp()
        grid = pair.shape[-2:]
        aligned = self.warp(pair.flip(0), 2 * resize(flow, grid))
        raw = (a - b).abs()
        correction = ((aligned - pair).abs() - raw) * resize(confidence, grid)
        # Retain at least half the original signal even in confidently matched areas.
        gate = self.blend(raw).clamp(0., .5)
        return raw + gate * correction.mean(0, keepdim=True)
