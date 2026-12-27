"""Optional second review of the original temporal expert before replacing a 4B mask."""
import numpy as np
import torch

from qwen_rs.change_review import review
from scripts import change_expert as study
from scripts.map_data import save_png
from scripts.night import checksum, parse, require


ARM = "rgb_vae"
PLAN = "1170f5d5050a05fdd6abb9cae9619b28ea3d3216b5cfef2a1e765049251e5cc8"
MARKER = "6d0ffbf08df4a480d2e536f431c7a9243e3a662210b51f6cf42d04a31d037ee2"
WEIGHTS = "165d677f671cba7c80843ed279d03f640c18f39a63925708fd91c7e39c83a809"


def load_model():
    path = study.OUT/"epoch.pt"
    marker = study.OUT/"inference.json"
    require(checksum(marker)==MARKER and checksum(path)==WEIGHTS and checksum(study.OUT/"plan.json")==PLAN,
            "Unknown change review weights")
    spec = parse(marker)
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["config"]==dict(plan=PLAN,index=spec["index"]) and spec["weights"]==WEIGHTS and
            spec["epoch"]==state["epoch"]==study.EPOCHS,"Unexpected review checkpoint")
    net = study.ChangeDecoder().to(memory_format=torch.channels_last)
    net.load_state_dict(state["models"][ARM],strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def proposal(images):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(study.cache.THREADS)
        return study.inference({ARM:load_model()},study.cache.aligned.encoder(),images)[ARM]
    finally:
        torch.set_num_threads(threads)


def reconsider(info,images,folder):
    if info["route"]!="temporal-small":
        return info
    result = dict(info,auto_selected=info["selected"],review="not_needed")
    if info["selected"]=="mask.png":
        return result
    require(info["selected"]==info["proposal"] and info["policy"]=="both","Unexpected original decision")
    candidate = proposal(images)
    require(candidate.dtype==np.bool_ and candidate.shape==images[0].shape[:2] and
            candidate.size==info["pixels"], "Different reviewer grid")
    area = int(candidate.sum())
    replace = bool(review(info["qwen_pixels"],info["expert_pixels"],area,candidate.size)["both"])
    name = "mask-review.png"
    save_png(folder/name,candidate.astype(np.uint8)*255)
    result.update(review="agree" if replace else "disagree",reviewer=ARM,reviewer_weights=WEIGHTS,
                  review_mask=name,review_pixels=area,review_policy="both",
                  selected=info["proposal"] if replace else "mask.png")
    return result
