"""Optional 512 RGB expert using Qwen, the FLUX.2 VAE and both SAM 3.1 image branches."""
import numpy as np
import torch

from scripts import land_sam_features as study
from scripts.map_data import LABELS, PALETTE, paint, save_png
from scripts.night import checksum, parse, require

PLAN = "b6fcfd01464896009f8cd4914cb87f10c8d91814df29eb10edc22adb74fea767"
WEIGHTS = "cbe927a71d338d8905647dd6c786c8c9952607ddcb7fc182e2d3780e4658221b"
AUDIT = "48eae494246d34c8f4fcf8570b223a454ec5b3cfe82cbb5a775aae0f0531dda4"


def load_model():
    path = study.OUT/"epoch.pt"
    require(checksum(path)==WEIGHTS and checksum(study.OUT/"plan.json")==PLAN and
            parse(study.OUT/"inference.json")==dict(weights=WEIGHTS,plan=PLAN),"Unknown SAM land weights")
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["epoch"]==study.EPOCHS and state["plan"]==parse(study.OUT/"plan.json"),
            "Incomplete SAM land training")
    net = study.build("dual").to(memory_format=torch.channels_last)
    net.load_state_dict(state["models"]["dual"],strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def classify(image):
    require(image.dtype==np.uint8 and image.shape==(512,512,3),"Expected a native 512 RGB tile")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        sam = study.cache.Sam31()
        torch.set_num_threads(study.cache.THREADS)
        net = load_model()
        vae = study.base.encoder()
        visual = study.fusion.visual.encoder()
        s = torch.from_numpy(study.cache.encode(sam,image))[None].float().contiguous(memory_format=torch.channels_last)
        x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
        q = torch.from_numpy(study.fusion.visual.encode(visual,x))[None].float().contiguous(memory_format=torch.channels_last)
        z = study.base.encode(vae,x).half().float()
        return study.predict({"dual":net},x,z,q,s)["dual"]
    finally:
        torch.set_num_threads(threads)


def predict(image,label,folder):
    require(label in range(1,len(LABELS)),"Unknown land category")
    code = classify(image)
    mask = code==label
    save_png(folder/"map-classes.png",code)
    save_png(folder/"map-legend.png",paint(code))
    save_png(folder/"mask-sam-land.png",mask.astype(np.uint8)*255)
    return dict(route="sam-land",selected="mask-sam-land.png",original="mask.png",class_ids="map-classes.png",
                color_map="map-legend.png",query=LABELS[label],label=label,classes=list(LABELS),
                palette=PALETTE.tolist(),foreground=int(mask.sum()),vision=study.fusion.visual.MODEL.name,
                vae=study.base.DIGESTS[study.base.VAE],sam=study.cache.WEIGHT,decoder_checkpoint=WEIGHTS,
                decoders=["dual"])
