"""Opt-in path_square map expert. RGB only. Keep the original mask separate."""
import numpy as np
import torch

from scripts import land_paths as study, land_sam_features as dense
from scripts.map_data import LABELS, PALETTE, paint, save_png
from scripts.night import checksum, parse, require


OUT = study.OUT
PLAN = "d5555e84d94a81ddc2907ab6e4d2d9f8075920e46d48d5f5afc0681cc7c11d9e"
WEIGHTS = "be1650708971062eebeefcfb5460de87ea2eb1a038674f9a459e143a1c86a8a8"
ARM = "path_square"
AUDIT = "358c44fc6a118f5226f40ee71ac4282ae9ee9f1eb93db8a151d4a174c1a80b67"
SEAL = "bf6db200a1dfc2e54906b52addadfc4214130a62dca833589d31d4b3ce41bd3f"


def load_model():
    require(checksum(OUT/"verified.sha256")==SEAL and checksum(OUT/"audit.json")==AUDIT
            and checksum(OUT/"plan.json")==PLAN
            and parse(OUT/"inference.json")==dict(plan=PLAN,weights=WEIGHTS)
            and checksum(OUT/"epoch.pt")==WEIGHTS,"Unverified multiscale expert")
    state = torch.load(OUT/"epoch.pt",map_location="cpu",weights_only=True)
    require(state["epoch"]==study.EPOCHS and state["steps"]==study.STEPS and
            state["plan"]==parse(OUT/"plan.json"),"Incomplete expert")
    net = study.build(ARM)
    net.load_state_dict(state["models"][ARM],strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def classify(image):
    require(image.dtype == np.uint8 and image.shape == (512, 512, 3), "Expected native 512 RGB")
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = load_model()
        sam = dense.cache.Sam31()
        torch.set_num_threads(dense.cache.THREADS)
        vae, vision = dense.base.encoder(), dense.fusion.visual.encoder()
        s = torch.from_numpy(dense.cache.encode(sam, image))[None].float().contiguous(memory_format=torch.channels_last)
        x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0, 3, 1, 2).float() / 127.5 - 1
        q = torch.from_numpy(dense.fusion.visual.encode(vision, x))[None].float().contiguous(
            memory_format=torch.channels_last)
        z = dense.base.encode(vae, x).half().float()
        return dense.predict({ARM: model}, x, z, q, s)[ARM]
    finally:
        torch.set_num_threads(before)


def predict(image, label, folder):
    require(label in range(1, len(LABELS)), "Unknown land category")
    code = classify(image)
    mask = code == label
    selected = "mask-path-square.png"
    save_png(folder / "map-classes.png", code)
    save_png(folder / "map-legend.png", paint(code))
    save_png(folder / selected, mask.astype(np.uint8) * 255)
    return dict(route="path-square", selected=selected, original="mask.png", class_ids="map-classes.png",
                color_map="map-legend.png", query=LABELS[label], label=label, classes=list(LABELS),
                palette=PALETTE.tolist(), foreground=int(mask.sum()), vision=dense.fusion.visual.MODEL.name,
                vae=dense.base.DIGESTS[dense.base.VAE], sam=dense.cache.WEIGHT, decoder_checkpoint=WEIGHTS,
                decoders=[ARM])
