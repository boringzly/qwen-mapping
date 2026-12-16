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
        if min(vars(tune).values()) < 0 or tune.vision_layers > len(blocks):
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

    def forward(self, images, prompt):
        n, _, h, w = images.shape
        cfg = self.net.config
        v = cfg.vision_config
        gh, gw, m = h // v.patch_size, w // v.patch_size, v.spatial_merge_size
        pixels = patchify(images.to(self.net.visual.dtype), v)
        grid = torch.tensor([[1, gh, gw]] * n, device=images.device)
        ids, span = self.sequence(prompt, n, (gh//m)*(gw//m), images.device)

        # Recover spatial detail before Qwen's patch merger, without running ViT twice.
        maps = []
        def capture(module, args, tokens):
            maps.append(unmerge(tokens, n, gh, gw, m))
        blocks = self.net.visual.blocks
        hooks = [blocks[i].register_forward_hook(capture) for i in (len(blocks)//2-1, -1)]
        try:
            mixed = self.train_vision and images.is_cuda and pixels.dtype in (torch.float16, torch.bfloat16)
            with torch.autocast("cuda", dtype=pixels.dtype) if mixed else nullcontext():
                states = self.net(input_ids=ids, pixel_values=pixels, image_grid_thw=grid,
                                  use_cache=False, return_dict=True).last_hidden_state
        finally:
            for hook in hooks:
                hook.remove()
        # Causality isolates the router from the dataset's image content and image count.
        language = states[:, span].float().mean(dim=1)
        context = states[:, -1].float()
        tokens = states[ids == cfg.image_token_id]
        spatial = tokens.view(n, gh//m, gw//m, -1).permute(0, 3, 1, 2).float()
        return language, context, spatial, torch.cat(maps, dim=1).float()
