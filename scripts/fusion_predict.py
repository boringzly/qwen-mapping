"""Inference using frozen 512 RGB experts. No examples or validation files are required."""
import numpy as np
import torch

from scripts import land_fusion as study
from scripts.map_data import LABELS, PALETTE, paint, save_png
from scripts.night import checksum, parse, require

PLAN = "e168afb59198cb9df9c4ab3b7c05ede42d2348c38a460e878704d882c7419a22"
WEIGHTS = "22c85a413af03a8d7f708ff57e16b4ed0ac173f25b33720163daf21272c79411"


def load_models(mode):
    require(mode in ("fusion","vote"),"Unknown land expert")
    path = study.OUT/"epoch.pt"
    require(checksum(path)==WEIGHTS and checksum(study.OUT/"plan.json")==PLAN and
            parse(study.OUT/"inference.json")==dict(weights=WEIGHTS,plan=PLAN),
            "Expected the verified Qwen and FLUX feature decoders")
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["epoch"]==study.EPOCHS and state["plan"]==parse(study.OUT/"plan.json"),
            "Different feature checkpoint")
    models = {}
    for k in (study.ARMS if mode=="vote" else ("joint",)):
        model = study.Fusion(k).to(memory_format=torch.channels_last)
        model.load_state_dict(state["models"][k],strict=True)
        models[k] = model.eval().requires_grad_(False)
    return models


def select(maps,mode):
    if mode=="fusion":
        return maps["joint"]
    require(mode=="vote" and set(maps)==set(study.ARMS),"Expected three maps")
    # Majority class, with joint as the tie-breaker when all three classes differ.
    return np.where(maps["vae"]==maps["qwen"],maps["vae"],maps["joint"])


@torch.inference_mode()
def classify(image,mode):
    require(image.shape==(512,512,3) and image.dtype==np.uint8,"Expected one native 512 RGB tile")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(study.visual.THREADS)
        models = load_models(mode)
        x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
        return study.predict(models,x,study.base.encoder(),study.visual.encoder())
    finally:
        torch.set_num_threads(previous)


def predict(image,label,folder,mode):
    require(label in range(1,len(LABELS)),"Unknown class")
    maps = classify(image,mode)
    code = select(maps,mode)
    selected = f"mask-{mode}.png"
    save_png(folder/"map-classes.png",code)
    save_png(folder/"map-legend.png",paint(code))
    save_png(folder/selected,(code==label).astype(np.uint8)*255)
    report = dict(route=mode,selected=selected,original="mask.png",class_ids="map-classes.png",
                  color_map="map-legend.png",query=LABELS[label],label=label,classes=list(LABELS),
                  palette=PALETTE.tolist(),foreground=int((code==label).sum()),
                  vision=study.visual.MODEL.name,vae=study.base.DIGESTS[study.base.VAE],
                  decoder_checkpoint=WEIGHTS,decoders=list(maps))
    if mode=="vote":
        split = (maps["qwen"]!=maps["vae"])|(maps["qwen"]!=maps["joint"])
        save_png(folder/"map-disagreement.png",split.astype(np.uint8)*255)
        report.update(disagreement="map-disagreement.png",disagreement_pixels=int(split.sum()))
    return report
