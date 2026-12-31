"""One causal sequence per request: user text, visual tokens, assistant prefix."""
from dataclasses import dataclass
from contextlib import nullcontext

import torch
from torch import nn
from transformers import (AutoConfig, AutoTokenizer, Qwen3VLConfig, Qwen3VLForConditionalGeneration,
                          Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration)

from pixels import patchify, unmerge

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
FAMILIES = {"qwen3_vl": Qwen3VLForConditionalGeneration,
            "qwen3_vl_moe": Qwen3VLMoeForConditionalGeneration}


@dataclass
class Tuning:
    rank: int = 8
    text_layers: int = 4
    vision_layers: int = 0
    expert_layers: int = 0
    multiscale: bool = False
    explicit_mask: bool = True
    local_match: bool = False
    detail_gate: bool = False
    presence: bool = False
    native_fusion: bool = False
    adaptive_fusion: bool = False
    small_head: bool = False
    contour_refine: bool = False
    temporal_align: bool = False
    spectral: bool = False
    mask_refine: bool = False
    land_aux: bool = False
    edge_decoder: bool = False
    change_decoder: bool = False
    prompt_edge: bool = False
    hires_decoder: bool = False
    pair_align: bool = False
    change_proposal: bool = False
    change_cascade: bool = False
    change_verifier: bool = False
    region_decoder: bool = False
    query_decoder: bool = False
    semantic_bridge: bool = False
    mask_flow: bool = False
    evidence_decoder: int = 0
    dino_layers: int = 0
    deep_fusion: bool = False
    fine_land: bool = False
    label_head: str = ""

    def __post_init__(self):
        if self.dino_layers not in (0,1,2,4) or self.label_head not in ("","direct","diffusion","flow","feedback","onepass","categorical"):
            raise ValueError("Unsupported DINO depth or label decoder")
        if self.label_head in ("flow","feedback") and not self.deep_fusion:
            raise ValueError("Aligned flow requires three satellite feature grids")
        if (self.dino_layers or self.deep_fusion or self.fine_land or self.label_head) and self.evidence_decoder!=10:
            raise ValueError("Satellite extensions require the joint DINOv3 adapter (mode 10)")
        if self.evidence_decoder>=3 and not self.semantic_bridge:
            raise ValueError("Map fusion requires the semantic bridge")
        if self.evidence_decoder not in range(14) or (self.evidence_decoder and
                (not self.query_decoder or self.spectral)):
            raise ValueError("Evidence decoding needs the RGB query decoder and a supported mode")
        if self.query_decoder and not self.native_fusion:
            raise ValueError("Mask queries require native features")
        if (self.semantic_bridge or self.mask_flow) and not self.query_decoder:
            raise ValueError("Semantic exchange and flow require the query decoder")
        if self.semantic_bridge and (self.land_aux or self.spectral):
            raise ValueError("The semantic bridge uses its own RGB land head")
        if self.change_cascade and (not self.change_decoder or self.change_proposal):
            raise ValueError("Cascade requires the change decoder and replaces the previous proposal head")
        if self.change_verifier and not self.change_cascade:
            raise ValueError("Verification requires the change cascade")
        if self.region_decoder and (not self.native_fusion or self.edge_decoder or self.prompt_edge or self.contour_refine):
            raise ValueError("Region decoder needs native RGB and its own contour head")
        if self.change_proposal and not self.change_decoder:
            raise ValueError("Change proposals require the change decoder")
        if (self.prompt_edge or self.hires_decoder or self.pair_align) and not self.native_fusion:
            raise ValueError("Detail decoders and alignment require native RGB features")
        if self.prompt_edge and (self.edge_decoder or self.contour_refine):
            raise ValueError("Choose one boundary decoder")
        if self.pair_align and self.temporal_align:
            raise ValueError("Choose one native alignment method")
        if (self.land_aux or self.edge_decoder or self.change_decoder) and not self.native_fusion:
            raise ValueError("Land supervision and detail decoders require native RGB features")
        if self.spectral and not self.native_fusion:
            raise ValueError("Spectral fusion requires native RGB features")
        if (self.contour_refine or self.temporal_align or self.mask_refine) and not self.native_fusion:
            raise ValueError("Mask and temporal refinement require native RGB features")
        if (self.adaptive_fusion or self.small_head) and not self.native_fusion:
            raise ValueError("Adaptive fusion and the small-object head require native RGB features")


class LoRALinear(nn.Module):
    """Keep adapter weights FP32 even with a half precision backbone."""
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        y = self.base(x)
        return y + (2 * self.up(self.down(x.float()))).to(y.dtype)


def tiny_config(moe):
    """Offline structural test, including DeepStack, M-RoPE and optionally sparse experts."""
    text = dict(vocab_size=4096, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                num_attention_heads=3, head_dim=16, num_key_value_heads=1, pad_token_id=0,
                bos_token_id=1, eos_token_id=2, use_cache=False,
                rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3], mrope_interleaved=True))
    if moe:
        text.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32)
    vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=16,
                  temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64,
                  out_hidden_size=48, deepstack_visual_indexes=[0])
    cls = Qwen3VLMoeConfig if moe else Qwen3VLConfig
    return cls(text_config=text, vision_config=vision, image_token_id=3, video_token_id=4,
               vision_start_token_id=5, vision_end_token_id=6, attn_implementation="sdpa")


def load_weights(name, cfg, dtype):
    # Released checkpoints are keyed as model.visual.* and model.language_model.*.
    # The bare base class in 4.57 can miss these prefixed weights.
    full, info = FAMILIES[cfg.model_type].from_pretrained(
        name, config=cfg, dtype=dtype, attn_implementation="sdpa", output_loading_info=True)
    missing = [key for key in info["missing_keys"] if key != "lm_head.weight"]
    if missing or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"Incomplete Qwen checkpoint: {missing[:5]} {info['error_msgs']}")
    return full.model


def load_model(name, dtype):
    if name in ("tiny-dense", "tiny-moe"):
        cfg = tiny_config(name == "tiny-moe")
        return FAMILIES[cfg.model_type](cfg).model, None
    cfg = AutoConfig.from_pretrained(name)
    if cfg.model_type not in FAMILIES:
        raise ValueError(f"Unsupported backbone {cfg.model_type}, expected {list(FAMILIES)}")
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.convert_tokens_to_ids("<|image_pad|>") != cfg.image_token_id:
        raise ValueError("Image token and checkpoint do not match")
    return load_weights(name, cfg, dtype), tokenizer


def signature(cfg):
    # Do not bind checkpoints to local directories or device dtype.
    text, vis = cfg.text_config, cfg.vision_config
    return dict(family=cfg.model_type, text_width=text.hidden_size, layers=text.num_hidden_layers,
                experts=getattr(text, "num_experts", 0), visual_width=vis.hidden_size,
                depth=vis.depth, patch=vis.patch_size, merge=vis.spatial_merge_size)


class Backbone(nn.Module):
    def __init__(self, model, tokenizer, tune):
        super().__init__()
        self.net = model.requires_grad_(False)
        self.tokenizer = tokenizer
        self.spec = signature(model.config)
        self.vision_width = 2 * self.spec["visual_width"]
        self.text_width = self.spec["text_width"]
        layers, blocks = model.language_model.layers, model.visual.blocks
        if min(tune.rank,tune.text_layers,tune.vision_layers,tune.expert_layers) < 0 or tune.vision_layers > len(blocks):
            raise ValueError("Invalid number of layers or LoRA rank")
        if tune.rank and tune.text_layers:
            for layer in layers[-tune.text_layers:]:
                for name in ("q_proj", "v_proj"):
                    attn = layer.self_attn
                    setattr(attn, name, LoRALinear(getattr(attn, name), tune.rank))
        if tune.vision_layers:
            for block in blocks[-tune.vision_layers:]:
                # Keep master weights and Adam moments in FP32. Small visual updates
                # can disappear when applied directly to BF16 parameters.
                block.float().requires_grad_(True)
        self.train_vision = bool(tune.vision_layers)
        self.multiscale = tune.multiscale
        self.explicit_mask = tune.explicit_mask
        self.local_match = tune.local_match
        self.detail_gate = tune.detail_gate
        self.presence = tune.presence
        self.native_fusion = tune.native_fusion
        self.adaptive_fusion = tune.adaptive_fusion
        self.small_head = tune.small_head
        self.contour_refine = tune.contour_refine
        self.temporal_align = tune.temporal_align
        self.mask_refine = tune.mask_refine
        self.land_aux = tune.land_aux
        self.edge_decoder = tune.edge_decoder
        self.change_decoder = tune.change_decoder
        self.change_proposal = tune.change_proposal
        self.change_cascade = tune.change_cascade
        self.change_verifier = tune.change_verifier
        self.region_decoder = tune.region_decoder
        self.query_decoder = tune.query_decoder
        self.semantic_bridge = tune.semantic_bridge
        self.mask_flow = tune.mask_flow
        self.evidence_decoder = tune.evidence_decoder
        self.satellite_options = dict(dino_layers=tune.dino_layers,deep_fusion=tune.deep_fusion,
                                      fine_land=tune.fine_land,label_head=tune.label_head)
        self.prompt_edge = tune.prompt_edge
        self.hires_decoder = tune.hires_decoder
        self.pair_align = tune.pair_align
        self.spectral = tune.spectral
        if tune.expert_layers:
            experts = [l.mlp.experts for l in layers if hasattr(l.mlp, "experts")]
            if len(experts) < tune.expert_layers:
                raise ValueError("--expert-layers needs a matching Qwen3-VL MoE backbone")
            for expert in experts[-tune.expert_layers:]:
                expert.requires_grad_(True)

    def encode(self, s):
        if self.tokenizer is None:
            # Deterministic toy vocabulary. Only used for tiny CPU fixtures.
            return [16 + ord(c) % 4080 for c in s]
        return self.tokenizer.encode(s, add_special_tokens=False)

    def sequence(self, prompt, count, per_image, device):
        if not prompt.strip() or "<|" in prompt:
            raise ValueError("Expected a nonempty plain-text instruction")
        cfg = self.net.config
        prefix = self.encode("<|im_start|>user\n")
        text = self.encode(prompt.strip())
        if not 1 <= len(text) <= 256:
            raise ValueError("Expected 1 to 256 instruction tokens")
        image = [cfg.vision_start_token_id] + [cfg.image_token_id] * per_image + [cfg.vision_end_token_id]
        ids = prefix + text + image * count + self.encode("<|im_end|>\n<|im_start|>assistant\n")
        return torch.tensor([ids], device=device), slice(len(prefix), len(prefix)+len(text))

    def paired_states(self, sequences, pixels, grid):
        """Two independent causal sequences sharing one differentiable ViT pass."""
        cfg = self.net.config
        lengths = [s.shape[1] for s, _ in sequences]
        ids = torch.nn.utils.rnn.pad_sequence([s[0] for s, _ in sequences], batch_first=True,
                                             padding_value=cfg.text_config.pad_token_id or 0)
        ends = torch.tensor(lengths, device=ids.device)
        mask = torch.arange(ids.shape[1], device=ids.device)[None] < ends[:, None]
        image_mask = ids == cfg.image_token_id
        features, deep = self.net.get_image_features(pixels, grid)
        embedded = self.net.get_input_embeddings()(ids)
        repeated = features[0].to(embedded.dtype).repeat(len(sequences), 1)
        embedded = embedded.masked_scatter(image_mask[..., None], repeated)
        positions, _ = self.net.get_rope_index(ids, grid.repeat(len(sequences), 1),
                                               attention_mask=mask.long())
        states = self.net.language_model(
            inputs_embeds=embedded, position_ids=positions, attention_mask=mask.long(),
            visual_pos_masks=image_mask, deepstack_visual_embeds=[t.repeat(len(sequences), 1) for t in deep],
            use_cache=False, return_dict=True).last_hidden_state
        language = torch.stack([states[i, span].float().mean(0) for i, (_, span) in enumerate(sequences)])
        context = states[torch.arange(len(sequences), device=ids.device), ends-1].float()
        return language, context, states[image_mask]

    def forward(self, images, prompt, paired_prompt=None):
        n, _, h, w = images.shape
        cfg = self.net.config
        v = cfg.vision_config
        gh, gw, m = h // v.patch_size, w // v.patch_size, v.spatial_merge_size
        pixels = patchify(images.to(self.net.visual.dtype), v)
        grid = torch.tensor([[1, gh, gw]] * n, device=images.device)
        ids, span = self.sequence(prompt, n, (gh//m)*(gw//m), images.device)
        if paired_prompt is not None and n != 1:
            raise ValueError("Paired instructions require a single common image")

        # Recover spatial detail before Qwen's patch merger, without running ViT twice.
        maps = []
        def capture(module, args, tokens):
            maps.append(unmerge(tokens, n, gh, gw, m))
        blocks = self.net.visual.blocks
        levels = [max(0, len(blocks)*i//4-1) for i in (1,2,3,4)]
        selected = sorted(set(levels)) if self.query_decoder else [levels[1],levels[3]]
        hooks = [blocks[i].register_forward_hook(capture) for i in selected]
        try:
            mixed = self.train_vision and images.is_cuda and pixels.dtype in (torch.float16, torch.bfloat16)
            with torch.autocast("cuda", dtype=pixels.dtype) if mixed else nullcontext():
                if paired_prompt is None:
                    # M-RoPE repeats temporal positions. An explicit mask prevents
                    # transformers from mistaking these repeats for packed examples.
                    states = self.net(input_ids=ids, pixel_values=pixels, image_grid_thw=grid,
                                      attention_mask=torch.ones_like(ids) if self.explicit_mask else None,
                                      use_cache=False, return_dict=True).last_hidden_state
                    language = states[:, span].float().mean(dim=1)
                    context = states[:, -1].float()
                    tokens = states[ids == cfg.image_token_id]
                else:
                    other = self.sequence(paired_prompt, 1, (gh//m)*(gw//m), images.device)
                    language, context, tokens = self.paired_states([(ids, span), other], pixels, grid)
        finally:
            for hook in hooks:
                hook.remove()
        spatial = tokens.view(-1, gh//m, gw//m, self.text_width).permute(0, 3, 1, 2).float()
        if self.query_decoder:
            ordered = tuple(maps[selected.index(i)] for i in levels)
            patches = torch.cat((ordered[1],ordered[3]),dim=1).float()
            return language, context, spatial, patches, ordered
        return language, context, spatial, torch.cat(maps, dim=1).float()
