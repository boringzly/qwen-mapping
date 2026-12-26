"""Optional SAM map expert trained with relative label offsets. No shift is applied here."""
import numpy as np
import torch

from scripts import land_sam_features as dense
from scripts.map_data import ROOT, PALETTE, LABELS, paint, save_png
from scripts.night import checksum, parse, require


OUT = ROOT / "land-registration"
PLAN = "8a263250865aa3dff9c3e47bba3415a37e1303819b4edcdb221c7baf827f10c7"
WEIGHTS = "a5e38fa4a3202d14bef7c6b588a8301fe51b79007f0331efd76046efd8712b09"
ARM = "to_center"


def load_model():
    path = OUT / "epoch.pt"
    require(checksum(path) == WEIGHTS and checksum(OUT / "plan.json") == PLAN and
            parse(OUT / "inference.json") == dict(weights=WEIGHTS, plan=PLAN), "Unexpected centered model")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["epoch"] == dense.EPOCHS and state["plan"] == parse(OUT / "plan.json"),
            "Unfinished registration trial")
    model = dense.build("dual").to(memory_format=torch.channels_last)
    model.load_state_dict(state["models"][ARM], strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def classify(image):
    require(image.dtype == np.uint8 and image.shape == (512, 512, 3), "Expected native 512 RGB")
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        sam = dense.cache.Sam31()
        torch.set_num_threads(dense.cache.THREADS)
        model = load_model()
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
    selected = "mask-sam-centered.png"
    save_png(folder / "map-classes.png", code)
    save_png(folder / "map-legend.png", paint(code))
    save_png(folder / selected, mask.astype(np.uint8) * 255)
    return dict(route="sam-centered", selected=selected, original="mask.png", class_ids="map-classes.png",
                color_map="map-legend.png", query=LABELS[label], label=label, classes=list(LABELS),
                palette=PALETTE.tolist(), foreground=int(mask.sum()), vision=dense.fusion.visual.MODEL.name,
                vae=dense.base.DIGESTS[dense.base.VAE], sam=dense.cache.WEIGHT, decoder_checkpoint=WEIGHTS,
                decoders=[ARM])
