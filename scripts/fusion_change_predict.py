"""Opt-in native RGB change expert. Small and large cases reuse the same 1% cutoff."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from qwen_rs.temporal_selection import select
from scripts import temporal_train as study, temporal_predict as original
from scripts.map_data import save_png
from scripts.night import checksum, parse, require


WEIGHTS = "bb6d2ba52fb4f12538c3416e32f3e1b0a5669d2da92769b6eedd56c5fa5152ed"
FROZEN = "b59498173d3e1174ff92c0c2e9eca461a231f9ff7a0c3aa9b5292d51de59f544"
ARM, MODE = "joint", "both_open"


def load_model():
    path,meta = study.OUT/"epoch.pt",study.OUT/"inference.json"
    require(checksum(path)==WEIGHTS and checksum(meta)==FROZEN and parse(meta)["weights"]==WEIGHTS,
            "Unknown temporal weights")
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["epoch"]==study.EPOCHS, "Incomplete temporal model")
    net = study.TemporalFusion(ARM).to(memory_format=torch.channels_last)
    net.load_state_dict(state["models"][ARM],strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def proposal(images):
    """Same encoders, input layout, resampling, threshold and CPU parallelism as temporal_eval."""
    require(original.supported(images), "Expected native co-registered RGB pair")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        model = load_model()
        vae = study.base.cache.aligned.encoder()
        vision = study.vision.visual.encoder()
        z = study.base.cache.encode(vae,images)
        v = study.vision.encode(vision,images)
        args = [torch.from_numpy(a)[None] for a in (np.stack(images),z,v)]
        logits = model(*study.inputs(*args)[ARM])
        require(torch.isfinite(logits).all(), "Nonfinite temporal scores")
        out = F.interpolate(logits,images[0].shape[:2],mode="bilinear",align_corners=False)
        return (out[0,0]>=0).numpy()
    finally:
        torch.set_num_threads(threads)


def predict(images,folder):
    require(original.supported(images), "Unsupported temporal input")
    with Image.open(folder/"mask.png") as src:
        binary = np.asarray(src)
    require(binary.shape==images[0].shape[:2] and np.isin(binary,[0,255]).all(),
            "Incompatible original mask")
    q = binary>0
    expert = proposal(images)
    _,take = select(MODE,q,expert)
    save_png(folder/"mask-fusion.png",expert.astype(np.uint8)*255)
    save_png(folder/"fusion-difference.png",original.disagreement(q,expert))
    return dict(route="temporal-fusion",proposal="mask-fusion.png",comparison="fusion-difference.png",
                selected="mask-fusion.png" if take else "mask.png",threshold=.5,policy=MODE,decoder=ARM,
                specialist=WEIGHTS,qwen_pixels=int(q.sum()),expert_pixels=int(expert.sum()),pixels=q.size,
                qwen_only=int((q&~expert).sum()),specialist_only=int((expert&~q).sum()),overlap=int((expert&q).sum()))
