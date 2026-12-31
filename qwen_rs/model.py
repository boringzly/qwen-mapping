"""Shared Qwen features, learned instruction router and spatial heads."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from pixels import decoder, objective
from . import detection
from .proposals import ChangeProposal
from .cascade import ChangeCascade, ChangeVerifier, RegionDecoder
from .query import MaskFlow, QueryDecoder, SemanticBridge
from .evidence import EvidenceDecoder
from .joint import ChangeDecoder, EdgeDecoder, LandAux
from .detail import HiresDecoder, PairAlign, PromptEdge
from .native import (AdaptiveFusion, ContourRefine, MaskRefine, NativeFusion, SmallHead, SpectralFusion, TemporalAlign,
                     contour_loss, focus_loss, resize)

TASKS = ("segment", "change", "detect")


def spectral_distillation(rgb, fused, target, temperature=2.):
    """One-way Bernoulli KL on valid pixels where the NIR view better matches the label."""
    size = target.shape[-2:]
    student = resize(rgb["output"].float(), size)/temperature
    teacher = resize(fused["output"].detach().float(), size)/temperature
    truth = target.to(student.device)
    # Do not transfer a worse or wrong teacher decision. Balance sparse foreground and background.
    good = ((teacher.detach()-student.detach())*(2*truth-1) > 0) & ((teacher >= 0) == (truth > 0))
    p = teacher.sigmoid()
    kl = (F.softplus(student)-F.softplus(teacher)-p*(student-teacher)) * temperature**2
    total = student.new_zeros(())
    parts = student.new_zeros(())
    for cls in (0, 1):
        valid = truth == cls
        total = total + (kl*(good & valid)).sum()/valid.sum().clamp_min(1)
        parts = parts + valid.any().float()
    return total/parts.clamp_min(1)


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


class LocalMatch(nn.Module):
    """Bidirectional 3x3 feature matching at stride 16, with masked padding."""
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(64, 32, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(1, 1, 9, 1, 1))
        self.delta = nn.Conv2d(128, 64, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, a, b):
        source = torch.cat((a, b))
        h, w = source.shape[-2:]

        def windows(t):
            return F.unfold(t, 3, padding=1).reshape(t.shape[0], t.shape[1], 9, h, w)

        q = F.normalize(self.project(source), dim=1)
        score = 8 * (q.unsqueeze(2) * windows(q.flip(0))).sum(1, keepdim=True) + self.bias
        valid = windows(source.new_ones(1, 1, h, w)).bool()
        attention = score.masked_fill(~valid, -torch.inf).softmax(2)
        aligned = (windows(source.flip(0)) * attention).sum(2)
        residual = (source-aligned).abs().mean(0, keepdim=True)
        return self.delta(torch.cat([(a-b).abs(), residual], dim=1))


class DetailGate(nn.Module):
    """Select fine detail and dilated context independently at each location."""
    def __init__(self):
        super().__init__()
        self.local = nn.Conv2d(64, 64, 5, padding=2, groups=64)
        self.wide = nn.Conv2d(64, 64, 7, padding=9, dilation=3, groups=64)
        self.gate = nn.Conv2d(2, 2, 7, padding=3)
        self.out = nn.Conv2d(64, 64, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        fine = self.local(x)
        wide = self.wide(fine)
        context = torch.cat([fine, wide], 1)
        summary = torch.cat([context.mean(1, keepdim=True), context.amax(1, keepdim=True)], 1)
        a, b = self.gate(summary).softmax(1).chunk(2, dim=1)
        return x + self.out(a*fine+b*wide)


class Presence(nn.Module):
    """Learn one image-pair logit by attention pooling, without vetoing the pixel mask."""
    def __init__(self):
        super().__init__()
        self.pool = nn.Conv2d(64, 1, 1)
        self.score = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))

    def forward(self, x):
        weights = self.pool(x).flatten(2).softmax(-1)
        return self.score((weights*x.flatten(2)).sum(-1)).flatten()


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
        self.local_match = LocalMatch() if backbone.local_match else None
        self.detail_gate = DetailGate() if backbone.detail_gate else None
        self.presence = Presence() if backbone.presence else None
        self.native_fusion = NativeFusion() if backbone.native_fusion else None
        self.adaptive_fusion = AdaptiveFusion(d) if backbone.adaptive_fusion else None
        self.small_head = SmallHead() if backbone.small_head else None
        self.contour_refine = ContourRefine() if backbone.contour_refine else None
        self.temporal_align = TemporalAlign() if backbone.temporal_align else None
        self.mask_refine = None
        if getattr(backbone, "mask_refine", False):
            with torch.random.fork_rng(devices=[]):
                self.mask_refine = MaskRefine()
        self.spectral = None
        if getattr(backbone, "spectral", False):
            # Keep the same sampler and dropout streams as the RGB-only control.
            with torch.random.fork_rng(devices=[]):
                self.spectral = SpectralFusion()

        # Adding a branch must not alter the initialization of other experimental arms.
        for key, cls in (("land_aux",LandAux),("edge_decoder",EdgeDecoder),("change_decoder",ChangeDecoder),
                         ("prompt_edge",lambda: PromptEdge(d)),("hires_decoder",HiresDecoder),
                         ("pair_align",PairAlign),("change_proposal",ChangeProposal),
                         ("change_cascade",ChangeCascade),("change_verifier",ChangeVerifier),
                         ("region_decoder",RegionDecoder),
                         ("query_decoder",lambda: QueryDecoder(backbone.vision_width//2,d)),
                         ("semantic_bridge",lambda: SemanticBridge(backbone.vision_width)),
                         ("mask_flow",MaskFlow),("evidence_decoder",lambda: EvidenceDecoder(
                             d,backbone.evidence_decoder,visual=backbone.vision_width//2,
                             **getattr(backbone,"satellite_options",{})))):
            with torch.random.fork_rng(devices=[]):
                setattr(self,key,cls() if getattr(backbone,key,False) else None)

    def forward(self, images, prompt, supervise=None, paired_prompt=None, native=None, nir=None, dual=False,
                joint_land=False):
        if joint_land and ((self.land_aux is None and self.semantic_bridge is None)
                           or not self.training or supervise!="segment" or dual):
            raise ValueError("Joint land output requires supervised single-view segmentation")
        if nir is not None and self.spectral is None:
            raise ValueError("Checkpoint has no NIR branch")
        if dual and (nir is None or supervise != "segment" or not self.training):
            raise ValueError("Dual views are only for supervised segmentation training")
        if not 1 <= len(images) <= 2:
            raise ValueError("Supply one RGB image or a co-registered pair")
        if paired_prompt is not None and supervise not in ("segment", "detect"):
            raise ValueError("Paired queries are only for supervised single-image tasks")
        if self.native_fusion is not None:
            if (native is None or native.ndim != 4 or native.shape[:2] != images.shape[:2]
                    or native.dtype != torch.uint8):
                raise ValueError("Expected original uint8 RGB images for native fusion")
        language, context, tokens, patches, *extra = self.backbone(images, prompt, paired_prompt)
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
        if self.detail_gate is not None:
            x = self.detail_gate(x)
        if name == "change":
            a, b = x.chunk(2)
            x = self.temporal(torch.cat([(a-b).abs(), (a+b)*.5], 1))
            if self.local_match is not None:
                x = x + self.local_match(a, b)
        # Instruction and multimodal context modulate every output channel.
        gain, shift = self.condition(torch.cat([language, context], -1)).chunk(2, dim=-1)
        x = x * (1 + gain.tanh()[:, :, None, None]) + shift[:, :, None, None]
        # One Qwen pass for both views. No NIR operation is executed on RGB-only requests.
        args = (name, logits, language, native, paired_prompt, detail if joint_land else None,
                (extra[0],patches) if extra else None)
        if nir is not None and name == "segment":
            enriched, correction = self.spectral(native, nir, x)
            fused = self._decode(enriched, *args, correction=correction)
            if not dual:
                return fused
            rgb = self._decode(x, *args)
            rgb["fused"] = fused
            return rgb
        return self._decode(x, *args)

    def _decode(self, x, name, logits, language, native, paired_prompt, land_detail=None, levels=None, correction=None):
        head = self.heads[name]
        small = None
        contour = None
        edge = support = full_land = proposals = None
        candidate = coarse = rejection = None
        direct = flow_input = condition = None
        refinement = None
        if self.native_fusion is None:
            out = head(x)
        else:
            decoded = head[:-1](x)
            out = head[-1](decoded)
            specialist = name == "detect" and self.small_head is not None
            refine = self.contour_refine is not None and name == "segment"
            enhance = self.mask_refine is not None and name in ("segment","change")
            prompt_edge = name=="segment" and self.prompt_edge is not None
            edge_on = name=="segment" and (self.edge_decoder is not None or prompt_edge or self.region_decoder is not None)
            hires = name in ("segment","change") and self.hires_decoder is not None
            change_on = name=="change" and self.change_decoder is not None
            source_on = change_on or land_detail is not None
            need_features = specialist or self.adaptive_fusion is not None or refine or enhance or edge_on or source_on or hires
            query = name in ("segment","change") and self.query_decoder is not None
            args = (native, x, decoded, name, need_features or query, self.temporal_align, correction,
                    source_on, self.pair_align, query and self.semantic_bridge is not None)
            if self.training and torch.is_grad_enabled():
                local = checkpoint(self.native_fusion, *args, use_reentrant=False)
            else:
                local = self.native_fusion(*args)
            if need_features or query:
                residual, features = local[:2]
                if land_detail is not None and self.land_aux is not None:
                    full_land = self.land_aux(land_detail,local[2])
                if self.adaptive_fusion is not None:
                    gate = self.adaptive_fusion(features, language, out, name)
                    residual = residual * resize(gate, residual.shape[-2:])
            else:
                residual = local
            out = resize(out, residual.shape[-2:]) + residual
            if refine:
                out, contour = self.contour_refine(features, out)
            if enhance:
                out = self.mask_refine(features, out, name)
            if hires:
                if self.training and torch.is_grad_enabled():
                    out = checkpoint(self.hires_decoder, features, x, out, name, use_reentrant=False)
                else:
                    out = self.hires_decoder(features, x, out, name)
            if edge_on or change_on:
                decoder = self.edge_decoder if edge_on else self.change_decoder
                inputs = (features,out) if edge_on else (features,local[2],out)
                if prompt_edge:
                    decoder, inputs = self.prompt_edge, (features, out, language)
                if edge_on and self.region_decoder is not None:
                    decoder, inputs = self.region_decoder, (features, x, out)
                if self.training and torch.is_grad_enabled():
                    out, auxiliary = checkpoint(decoder,*inputs,use_reentrant=False)
                else:
                    out, auxiliary = decoder(*inputs)
                if edge_on:
                    edge = auxiliary
                else:
                    support = auxiliary
                    if self.change_proposal is not None:
                        inputs = (features, local[2], support, out)
                        if self.training and torch.is_grad_enabled():
                            out, proposals = checkpoint(self.change_proposal, *inputs, use_reentrant=False)
                        else:
                            out, proposals = self.change_proposal(*inputs)
                    if self.change_cascade is not None:
                        inputs = (features, local[2], x, support, out)
                        if self.training and torch.is_grad_enabled():
                            candidate, coarse = checkpoint(self.change_cascade, *inputs, use_reentrant=False)
                        else:
                            candidate, coarse = self.change_cascade(*inputs)
                        out = candidate
                        if self.change_verifier is not None:
                            out, rejection = self.change_verifier(features, local[2], coarse, candidate)
            if query:
                maps, patches = levels
                semantic = None
                if self.semantic_bridge is not None:
                    semantic, classes = self.semantic_bridge(patches, local[3])
                    if land_detail is not None:
                        full_land = classes
                inputs = (maps, features, x, language, out, semantic, name)
                if self.training and torch.is_grad_enabled():
                    out, direct, condition = checkpoint(self.query_decoder, *inputs, use_reentrant=False)
                else:
                    out, direct, condition = self.query_decoder(*inputs)
                if self.mask_flow is not None:
                    flow_input = out
                    if self.training and torch.is_grad_enabled():
                        out = checkpoint(self.mask_flow, condition, out, use_reentrant=False)
                    else:
                        out = self.mask_flow(condition, out)
            if query and self.evidence_decoder is not None:
                # Run both image towers once per image, including the optional tuned DINO tail.
                fine,clues = self.evidence_decoder.observe(native,name)
                args = (fine,clues,features,x,language,out,name)
                if self.evidence_decoder.mode>=3:
                    args += (classes if name=="segment" else None,)
                if self.evidence_decoder.mode==10:
                    args += (maps if name=="segment" else None,native)
                if self.training and torch.is_grad_enabled():
                    out = checkpoint(self.evidence_decoder,*args,use_reentrant=False)
                else:
                    out = self.evidence_decoder(*args)
                if self.evidence_decoder.mode>=3:
                    out,refinement = out
            if specialist:
                small = self.small_head(features, out, native.shape[-2:])
        result = {"task": name, "route": logits[:1], "output": out[:1]}
        if refinement and not self.training:
            if "raster_logits" in refinement:
                result.update(raster=refinement["raster_logits"],raster_first=refinement["raster_first"])
            elif name=="segment" and "map_logits" in refinement:
                result["raster"]=refinement["map_logits"]
        if refinement is not None and self.training:
            result["refinement"] = refinement
        if self.training and direct is not None:
            result["direct"] = direct
            if flow_input is not None:
                result.update(flow_input=flow_input, flow_condition=condition)
        if full_land is not None:
            result["land_logits"] = full_land
        if support is not None and self.training:
            result["support"] = support
            if proposals is not None:
                result["proposals"] = proposals
            if candidate is not None:
                result.update(candidate=candidate, coarse=coarse)
            if rejection is not None:
                result["rejection"] = rejection
        if edge is not None and self.training:
            result["edge_logits"] = edge
        if name == "change" and self.presence is not None:
            result["presence"] = self.presence(x)
        if paired_prompt is not None:
            result["paired"] = {"task": name, "route": logits[1:], "output": out[1:]}
        if small is not None:
            result["small"] = small[:1]
            if paired_prompt is not None:
                result["paired"]["small"] = small[1:]
        if contour is not None:
            result["contour"] = contour[:1]
            if paired_prompt is not None:
                result["paired"]["contour"] = contour[1:]
        return result

    @staticmethod
    def losses(pred, target, size, pos_weight=1., iou_weight=0., center_weight=1., presence_weight=0.,
               focus_weight=0.):
        name, z = pred["task"], pred["output"]
        if z is None:
            raise ValueError("Number of images incompatible with supervised task")
        label = torch.tensor([TASKS.index(name)], device=z.device)
        routing = F.cross_entropy(pred["route"], label)
        if name == "detect":
            spatial = detection.loss(z, target, size, iou_weight, center_weight, focus_weight)
            if "small" in pred:
                boxes = [b for b in target if (b[2]-b[0])*(b[3]-b[1]) <= 32**2]
                spatial = spatial + .35 * detection.loss(pred["small"], boxes, size, iou_weight, center_weight)
        else:
            z = F.interpolate(z, size[::-1], mode="bilinear", align_corners=False)
            target = target.to(z.device)
            valid = target >= 0
            # The microbatch contains one query. Exclude NoData from both BCE and Dice.
            spatial = objective(z[valid].view(1, 1, 1, -1), target[valid].view(1, 1, 1, -1),
                                pos_weight=pos_weight)
            if focus_weight:
                spatial = spatial + focus_weight * focus_loss(z, target, name)
            if "contour" in pred:
                spatial = spatial + .15 * contour_loss(pred["contour"], target)
            if name == "change" and presence_weight:
                has_change = (target > 0).any().float().reshape(1)
                spatial = spatial + presence_weight * F.binary_cross_entropy_with_logits(
                    pred["presence"], has_change)
        return routing, spatial


def decode(pred, size, threshold=.3):
    z = pred["output"]
    if z is None:
        raise ValueError("The instruction and image count disagree. Change detection requires "
                         "two aligned images. Segmentation and detection require one.")
    if pred["task"] == "detect":
        return detection.decode(z, size, threshold, small=pred.get("small"))
    return F.interpolate(z, size[::-1], mode="bilinear", align_corners=False)[0, 0] >= 0
