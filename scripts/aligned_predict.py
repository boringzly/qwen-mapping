"""Opt-in 512 px land expert. Inference reads only the input, released weights and metadata."""
import numpy as np
import torch
from torch.nn import functional as F

from scripts import map_aligned as m
from scripts.map_data import LABELS, PALETTE, paint, save_png
from scripts.night import parse, checksum, require


def load_decoder():
    path = m.OUT/"epoch.pt"
    digest = checksum(path)
    plan = m.plan()
    require(parse(m.OUT/"plan.json")==plan and parse(m.OUT/"inference.json")==
            dict(weights=digest,plan=checksum(m.OUT/"plan.json")), "Unverified aligned checkpoint")
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["epoch"]==m.EPOCHS and state["plan"]==plan, "Wrong land expert")
    net = m.decoder()
    net.load_state_dict(state["models"]["rgb_vae"],strict=True)
    return net.eval().requires_grad_(False),digest


@torch.inference_mode()
def classify(image):
    require(image.shape==(512,512,3) and image.dtype==np.uint8, "Expected a 512 px RGB tile")
    # BF16 VAE spatial decisions near ties depend on CPU parallel reductions.
    # Match map_aligned.run for this expert and restore the Qwen runtime on exit.
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        return _classify(image)
    finally:
        torch.set_num_threads(previous)


def _classify(image):
    net,digest = load_decoder()
    x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
    z = m.encode(m.encoder(),x)
    scores = net(m.features(x,z,"rgb_vae"))
    require(scores.shape==(1,11,128,128) and torch.isfinite(scores).all(), "Invalid land scores")
    code = F.interpolate(scores,(512,512),mode="bilinear",align_corners=False)[0].argmax(0)
    return code.byte().numpy(),digest


def predict(image,label,folder):
    require(label in range(1,len(LABELS)), "Expected a supported land class")
    code,digest = classify(image)
    selected = "mask-aligned.png"
    save_png(folder/"map-classes.png",code)
    save_png(folder/"map-legend.png",paint(code))
    save_png(folder/selected,(code==label).astype(np.uint8)*255)
    return dict(route="aligned",selected=selected,original="mask.png",class_ids="map-classes.png",
                color_map="map-legend.png",query=LABELS[label],label=label,classes=list(LABELS),
                palette=PALETTE.tolist(),foreground=int((code==label).sum()),
                encoder=m.DIGESTS[m.VAE],decoder_checkpoint=digest)
