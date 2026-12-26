"""A separate change proposal with optional whole-mask selection for small predictions."""
import numpy as np
import torch

from scripts import map_specialist as base
from scripts.map_data import ROOT, save_png
from scripts.night import checksum, require


WEIGHT = "2caf3028fc37e85407ed144be3504e104468ef3428262d10dd21971b2cc81f95"


def load_model():
    f = ROOT/"change"/"expert.safetensors"
    require(checksum(f)==WEIGHT,"Unknown change specialist")
    net = base.Specialist("change")
    net.load_state_dict(base.load_file(str(f)),strict=True)
    return net.eval().requires_grad_(False).to(memory_format=torch.channels_last)


def supported(images):
    return len(images)==2 and images[0].shape in ((512,512,3),(1024,1024,3)) and all(
        x.shape==images[0].shape and x.dtype==np.uint8 for x in images)


@torch.inference_mode()
def proposal(net,images):
    require(supported(images),"Two aligned native RGB inputs required")
    pair = torch.from_numpy(np.stack(images))[None].permute(0,1,4,2,3)
    with torch.autocast("cpu",dtype=torch.bfloat16):
        z = net(pair)[0,0]
    require(torch.isfinite(z).all() and tuple(z.shape)==images[0].shape[:2],"Invalid response")
    return (z>=0).numpy()


def disagreement(original,extra):
    require(original.shape==extra.shape and original.dtype==extra.dtype==np.bool_,"Invalid masks")
    colors = np.array([[0,0,0],[34,169,255],[255,156,38],[240,240,240]],np.uint8)
    return colors[original.astype(np.uint8)+2*extra.astype(np.uint8)]


def predict(images,folder,*,select_small=False):
    if not supported(images):
        return dict(route="unsupported",selected="mask.png")
    from PIL import Image
    with Image.open(folder/"mask.png") as src:
        original = np.array(src)>0
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        extra = proposal(load_model(),images)
    finally:
        torch.set_num_threads(threads)
    save_png(folder/"mask-temporal.png",extra.astype(np.uint8)*255)
    save_png(folder/"temporal-difference.png",disagreement(original,extra))
    result = dict(route="temporal",selected="mask.png",proposal="mask-temporal.png",
                comparison="temporal-difference.png",specialist=WEIGHT,threshold=.5,
                qwen_only=int((original&~extra).sum()),specialist_only=int((extra&~original).sum()),
                overlap=int((extra&original).sum()))
    if select_small:
        from qwen_rs.change_agreement import use_expert
        q,r = result["qwen_only"]+result["overlap"],result["specialist_only"]+result["overlap"]
        take = bool(use_expert(q,r,original.size)["both"])
        result.update(route="temporal-small",policy="both",qwen_pixels=q,expert_pixels=r,
                      pixels=original.size,selected=result["proposal"] if take else "mask.png")
    return result
