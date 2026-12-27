"""Multiscale Qwen, SAM and FLUX.2 VAE inference from RGB without training inputs."""
import numpy as np
import torch
from torch.nn import functional as F

from scripts import latent_predict, path_land_predict as direct, path_palette as gen
from scripts.map_data import LABELS, PALETTE, paint, save_png
from scripts.night import checksum, parse, require


PLAN = "6e8b0176f6a6bcc24004526b6cc2aeba7e2d556b0dc1abb02e178014fa46805a"
MODEL = "0621e1ca4787af814de2720e7fbab6537bd6e88157e4f24832b6d14827e59e85"
AUDIT = "eed48a3b1502fbc26a59595e665ba7671cdc7e6c9c2fd861ff774ce62bb3798a"
SEAL = "d18d6613a80a1a94350db440e44f02b0d4931d4b8d1e82696a8842133c470be4"
HARD = "path_hard"
REVIEW = "local_hard"


def load_generator():
    root = gen.OUT
    require(checksum(root/"verified.sha256")==SEAL and checksum(root/"audit.json")==AUDIT and
            checksum(root/"plan.json")==PLAN and checksum(root/"epoch.pt")==MODEL and
            parse(root/"inference.json")==dict(plan=PLAN,weights=MODEL), "Unknown map generator")
    state = torch.load(root/"epoch.pt",map_location="cpu",weights_only=True)
    require(state["plan"]==parse(root/"plan.json") and state["epoch"]==gen.EPOCHS and
            state["steps"]==gen.STEPS, "Incomplete generator")
    net = latent_predict.load_model()
    net.offset.load_state_dict(state["models"][HARD],strict=True)
    return net.eval().requires_grad_(False)


def review(semantic,raw):
    require(semantic.shape==(512,512) and semantic.dtype==np.uint8 and semantic.max()<len(LABELS)
            and raw.shape==(512,512,3) and raw.dtype==np.uint8, "Unaligned generation")
    code,near = gen.codec.colors(raw)
    return code,latent_predict.combine(semantic,code,near)


@torch.inference_mode()
def generate(image):
    require(image.dtype==np.uint8 and image.shape==(512,512,3),"Expected a native RGB image")
    dense = direct.dense
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        land = direct.load_model()
        net = load_generator()
        sam = dense.cache.Sam31()
        torch.set_num_threads(dense.cache.THREADS)
        vae,vision = dense.base.encoder(), dense.fusion.visual.encoder()
        s = torch.from_numpy(dense.cache.encode(sam,image))[None]
        x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
        q = torch.from_numpy(dense.fusion.visual.encode(vision,x))[None]
        z = dense.base.encode(vae,x).half().float()
        logits,args = gen.features(net,land,x,z,q,s)
        semantic = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
        anchor,patch = args[HARD]
        raw = gen.codec.decode(vae,anchor+net.offset(patch))
        return semantic,raw
    finally:
        torch.set_num_threads(threads)


def predict(image,label,folder):
    require(label in range(1,len(LABELS)), "Unknown land class")
    semantic,raw = generate(image)
    projected,final = review(semantic,raw)
    mask = final==label
    files = dict(rgb="map-generated-rgb.png",generated_classes="map-generated-classes.png",
                 direct_classes="map-direct-classes.png",class_ids="map-classes.png",
                 color_map="map-legend.png",selected="mask-generated-local.png")
    for name,arr in zip(files.values(),(raw,projected,semantic,final,paint(final),mask.astype(np.uint8)*255),
                        strict=True):
        save_png(folder/name,arr)
    return dict(**files,route="generated-local",original="mask.png",label=label,query=LABELS[label],
                classes=list(LABELS),palette=PALETTE.tolist(),foreground=int(mask.sum()),
                vision=direct.dense.fusion.visual.MODEL.name,vae=direct.dense.base.DIGESTS[direct.dense.base.VAE],
                sam=direct.dense.cache.WEIGHT,decoder_checkpoint=direct.WEIGHTS,generator_checkpoint=MODEL,
                palette_checkpoint=latent_predict.WEIGHTS,color_radius=latent_predict.COLOR_RADIUS,
                radius=latent_predict.RADIUS,decoders=[direct.ARM,HARD,REVIEW])
