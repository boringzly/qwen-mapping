"""Single opt-in edge-supervised land decoder. No dataset, ground truth or other decoder required."""
import numpy as np
import torch

from scripts import land_pyramid as study
from scripts.map_data import LABELS, PALETTE, paint, save_png
from scripts.night import checksum, parse, require

PLAN = "5dae719d55aa6d2269f4049564cd26e0dd62f3d9e053a2770bc13b3bc5f37928"
WEIGHTS = "9a3af78fe051c0e2a74f9eec65d2c885f6d8e840585810eb38fb7ed7b833d66b"
AUDIT = "9c4e62f6d124999267b3eeccfc1f20a719bc7f319da3aee7645d184ceca8a667"


def load_model():
    path = study.OUT/"epoch.pt"
    require(checksum(path)==WEIGHTS and checksum(study.OUT/"plan.json")==PLAN and
            parse(study.OUT/"inference.json")==dict(weights=WEIGHTS,plan=PLAN),"Wrong pyramid weights")
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["epoch"]==study.EPOCHS and state["plan"]==parse(study.OUT/"plan.json"),
            "Incomplete pyramid checkpoint")
    net = study.Pyramid().to(memory_format=torch.channels_last)
    net.load_state_dict(state["models"]["edge"],strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def classify(image):
    require(image.dtype==np.uint8 and image.shape==(512,512,3),"Expected one native 512 RGB tile")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(study.fusion.visual.THREADS)
        net = load_model()
        x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
        return study.predict(dict(edge=net),x,study.base.encoder(),study.fusion.visual.encoder())["edge"]
    finally:
        torch.set_num_threads(previous)


def predict(image,label,folder):
    require(label in range(1,len(LABELS)),"Unknown land category")
    code = classify(image)
    mask = code==label
    save_png(folder/"map-classes.png",code)
    save_png(folder/"map-legend.png",paint(code))
    save_png(folder/"mask-pyramid.png",mask.astype(np.uint8)*255)
    return dict(route="pyramid",selected="mask-pyramid.png",original="mask.png",class_ids="map-classes.png",
                color_map="map-legend.png",query=LABELS[label],label=label,classes=list(LABELS),
                palette=PALETTE.tolist(),foreground=int(mask.sum()),vision=study.fusion.visual.MODEL.name,
                vae=study.base.DIGESTS[study.base.VAE],decoder_checkpoint=WEIGHTS,decoders=["edge"])
