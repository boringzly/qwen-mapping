"""Opt-in two-decoder change review with shared encoders and unchanged segmentation and boxes."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from qwen_rs.temporal_review import select
from scripts import fusion_change_predict as parent
from scripts.map_data import save_png
from scripts.night import checksum, require

MODE = "compact"
FILES = ("mask.png", "mask-fusion.png", "mask-match.png")


@torch.inference_mode()
def proposals(images):
    study = parent.study
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        joint = parent.load_model()
        ckpt = study.OUT/"epoch.pt"
        require(checksum(ckpt)==parent.WEIGHTS,"Unexpected match model")
        match = study.TemporalFusion("match").to(memory_format=torch.channels_last)
        match.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["models"]["match"],strict=True)
        match.eval().requires_grad_(False)
        z = study.base.cache.encode(study.base.cache.aligned.encoder(),images)
        v = study.vision.encode(study.vision.visual.encoder(),images)
        args = study.inputs(*[torch.from_numpy(x)[None] for x in (np.stack(images),z,v)])
        masks = []
        for arm,net in (("joint",joint),("match",match)):
            logits = net(*args[arm])
            require(torch.isfinite(logits).all(),"Non-finite prediction")
            y = F.interpolate(logits,images[0].shape[:2],mode="bilinear",align_corners=False)
            masks.append((y[0,0]>=0).numpy())
        return masks
    finally:
        torch.set_num_threads(threads)


def predict(images,folder):
    require(parent.original.supported(images),"Expected two matching native RGB images")
    with Image.open(folder/FILES[0]) as src:
        raw = np.asarray(src)
    require(raw.shape==images[0].shape[:2] and np.isin(raw,[0,255]).all(),"Wrong source mask")
    q = raw>0
    joint,match = proposals(images)
    selected,i = select(MODE,q,joint,match)
    for name,mask in zip(FILES[1:],(joint,match),strict=True):
        save_png(folder/name,mask.astype(np.uint8)*255)
    diff = "compact-difference.png"
    save_png(folder/diff,parent.original.disagreement(q,selected))
    return dict(route="temporal-compact",proposal=FILES[1],reviewer=FILES[2],selected=FILES[i],
                comparison=diff,threshold=.5,policy=MODE,specialist=parent.WEIGHTS,
                qwen_pixels=int(q.sum()),expert_pixels=int(joint.sum()),match_pixels=int(match.sum()),
                pixels=q.size,selected_pixels=int(selected.sum()),source=("qwen","joint","match")[i])
