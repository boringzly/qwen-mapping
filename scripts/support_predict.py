"""Opt-in multi-class land decoder with per-tile training objectives. No dataset, ground truth or other decoder required."""
import numpy as np
import torch

from scripts import land_support as study
from scripts.map_data import LABELS, PALETTE, paint, save_png
from scripts.night import checksum, parse, require

PLAN = "5a5779922e14d0b7a3890cd0a1b151ac26a3e4ffe31001856de93b3676cff01c"
WEIGHTS = "b769441237e107bd0497cd5c9fdb7490e50530e175342f7f096a3e9fe3d55e7a"
AUDIT = "5aa8a96f59c443af23a05729a447fb0ad0cf9794a580d50cdd565375eb963ab9"


def load_model():
    path = study.OUT/"epoch.pt"
    require(checksum(path)==WEIGHTS and checksum(study.OUT/"plan.json")==PLAN and
            parse(study.OUT/"inference.json")==dict(weights=WEIGHTS,plan=PLAN),"Wrong support weights")
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["epoch"]==study.EPOCHS and state["plan"]==parse(study.OUT/"plan.json"),
            "Incomplete support checkpoint")
    net = study.parent.Pyramid().to(memory_format=torch.channels_last)
    net.load_state_dict(state["models"]["both"],strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def classify(image):
    require(image.dtype==np.uint8 and image.shape==(512,512,3),"Expected one native 512 RGB tile")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(study.fusion.visual.THREADS)
        net = load_model()
        x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
        return study.parent.predict(dict(both=net),x,study.base.encoder(),study.fusion.visual.encoder())["both"]
    finally:
        torch.set_num_threads(previous)


def predict(image,label,folder):
    require(label in range(1,len(LABELS)),"Unknown land category")
    code = classify(image)
    mask = code==label
    save_png(folder/"map-classes.png",code)
    save_png(folder/"map-legend.png",paint(code))
    save_png(folder/"mask-support.png",mask.astype(np.uint8)*255)
    return dict(route="support",selected="mask-support.png",original="mask.png",class_ids="map-classes.png",
                color_map="map-legend.png",query=LABELS[label],label=label,classes=list(LABELS),
                palette=PALETTE.tolist(),foreground=int(mask.sum()),vision=study.fusion.visual.MODEL.name,
                vae=study.base.DIGESTS[study.base.VAE],decoder_checkpoint=WEIGHTS,decoders=["both"])
