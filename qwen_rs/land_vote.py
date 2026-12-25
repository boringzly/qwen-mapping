"""Label-free instruction routing on three co-registered maps, Qwen and SAM 3.1."""
import numpy as np

from .experts import land_query
from .landcover import LABELS


def decide(prompt, route, logits, sam_mask, maps):
    """A fixed multiclass vote and two arbitration controls. No reference mask as input."""
    label = land_query(prompt)
    if (logits.ndim != 2 or not np.isfinite(logits).all() or sam_mask.shape != logits.shape
            or sam_mask.dtype != np.bool_ or set(maps) != {"qwen", "vae", "joint"}):
        raise ValueError("Missing or inconsistent expert inputs")
    if any(a.shape != logits.shape or a.dtype != np.uint8 or not a.size or a.max() >= len(LABELS)
           for a in maps.values()):
        raise ValueError("Invalid map grid or class")
    q = logits >= 0
    blank = np.zeros_like(q)
    selected = {k: v == label for k, v in maps.items()}
    # If all three classes differ, prefer the specialist with access to both encoders.
    code = np.where(maps["qwen"] == maps["vae"], maps["qwen"], maps["joint"])
    split = (selected["qwen"] != selected["vae"]) | (selected["qwen"] != selected["joint"])
    routed = route == "segment"
    outputs = dict(selected, base=q if routed else blank, sam=sam_mask if routed else blank)
    outputs["vote"] = (code == label) if routed else blank
    outputs["ask"] = np.where(split, q, selected["joint"]) if routed else blank
    outputs["ask_sam"] = np.where(split, sam_mask, selected["joint"]) if routed else blank
    return outputs, split
