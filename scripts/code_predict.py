"""Opt-in map generation with the boundary-trained head and frozen local color check."""
import numpy as np
import torch
from torch.nn import functional as F

from scripts import latent_predict as original
from scripts.map_data import ROOT, LABELS, PALETTE, paint, save_png
from scripts.night import checksum, parse, require


OUT = ROOT/"land-code-loss"
PLAN = "1460f44f0ac1e357a82a41cecff8b09e61097df564b06689a4a8d7f8cfc66c1c"
WEIGHTS = "e5ef97254be1af8effc4bccb9f9e22fab1dd3a9d1d2a2c369ba6de4be2fdcae5"
ARM = "code_boundary"
MIX_PLAN = "92080cfca02d9203a23b38ac0bebe8c9633c246aebe6df98334ea71b2f6b1e83"
MIX_WEIGHTS = "e366c6bfc56dd82aeb8fb89a1b708011552829e3200e08728209348107637fd8"
SUPPORT = {"latent-boundary":"semantic", "sam-flux":"mix_local", "sam-flux-centered":"to_center"}


def load_model():
    # Inference needs the two frozen checkpoints and their metadata, never training or validation masks.
    net = original.load_model()
    path = OUT/"epoch.pt"
    require(checksum(OUT/"plan.json")==PLAN and checksum(path)==WEIGHTS and
            parse(OUT/"inference.json")==dict(plan=PLAN,weights=WEIGHTS), "Unknown boundary checkpoint")
    state = torch.load(path,map_location="cpu",weights_only=True)
    cfg = parse(OUT/"plan.json")
    require(state["epoch"]==cfg["epochs"]==4 and state["plan"]==cfg and cfg["init"]==original.WEIGHTS
            and cfg["parent"]==original.PLAN and ARM in cfg["arms"], "Mismatched generator")
    net.offset.load_state_dict(state["models"][ARM],strict=True)
    return net.eval().requires_grad_(False)


def load_local():
    from scripts.land_mixer import build
    folder = ROOT/"land-mixer"
    path = folder/"epoch.pt"
    require(checksum(path)==MIX_WEIGHTS and checksum(folder/"plan.json")==MIX_PLAN and
            parse(folder/"inference.json")==dict(weights=MIX_WEIGHTS,plan=MIX_PLAN), "Unknown local decoder")
    state = torch.load(path,map_location="cpu",weights_only=True)
    require(state["plan"]==parse(folder/"plan.json") and state["epoch"]==4, "Incomplete local decoder")
    model = build("mix_local").to(memory_format=torch.channels_last)
    model.load_state_dict(state["models"]["mix_local"],strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def generate(image,mode="latent-boundary"):
    require(image.dtype==np.uint8 and image.shape==(512,512,3),"Expected a 512-pixel RGB tile")
    study = original.study
    support = SUPPORT[mode]
    threads = torch.get_num_threads()
    try:
        if support!="semantic":
            from scripts import centered_land_predict as centered
            torch.set_num_threads(1)
            sam = centered.dense.cache.Sam31()
        torch.set_num_threads(study.cache.THREADS)
        model = load_model()
        codec,vision = study.vae.encoder(),study.fusion.visual.encoder()
        x = torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
        z = study.vae.encode(codec,x).half().float()
        q = torch.from_numpy(study.fusion.visual.encode(vision,x))[None].float().contiguous(
            memory_format=torch.channels_last)
        logits,base,delta = model(x,z,q)
        require(torch.isfinite(logits).all() and torch.isfinite(base+delta).all(), "Invalid generated codes")
        if support=="semantic":
            semantic = F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0).byte().numpy()
        else:
            # Reuse the vision and VAE tensors. Only SAM needs another encoder pass.
            decoder = load_local() if support=="mix_local" else centered.load_model()
            s = torch.from_numpy(centered.dense.cache.encode(sam,image))[None].float().contiguous(
                memory_format=torch.channels_last)
            semantic = centered.dense.predict({support:decoder},x,z,q,s)[support]
        return semantic,study.cache.decode(codec,base+delta)
    finally:
        torch.set_num_threads(threads)


def predict(image,label,folder,mode="latent-boundary"):
    require(label in range(1,len(LABELS)) and mode in SUPPORT, "Unknown land category or expert")
    semantic,raw = generate(image,mode)
    code,near = original.study.cache.colors(raw)
    joint = original.combine(semantic,code,near)
    files = dict(raw="map-boundary-rgb.png")
    save_png(folder/files["raw"],raw)
    for prefix,name,classes in (("semantic_","semantic",semantic),("generated_","boundary",code),
                                ("","checked",joint)):
        paths = {"classes":("map-"+name+"-classes.png",classes),
                 "colors":("map-"+name+"-legend.png",paint(classes)),
                 "mask":("mask-"+name+".png",(classes==label).astype(np.uint8)*255)}
        for field,(path,data) in paths.items():
            files[prefix+field] = path
            save_png(folder/path,data)
    files["class_ids"] = files.pop("classes")
    if mode!="latent-boundary":
        from scripts import centered_land_predict as centered
        files.update(sam=centered.dense.cache.WEIGHT,support_checkpoint=(
            MIX_WEIGHTS if SUPPORT[mode]=="mix_local" else centered.WEIGHTS))
    return dict(**files,route=mode,selected=files["mask"],joint_mask=files["mask"],
                original="mask.png",query=LABELS[label],label=label,classes=list(LABELS),palette=PALETTE.tolist(),
                foreground=int((joint==label).sum()),pixels=int(joint.size),near_palette_pixels=int(near.sum()),
                joint_changed=int((joint!=semantic).sum()),local_radius=original.RADIUS,
                color_radius=original.COLOR_RADIUS,vision=original.study.fusion.visual.MODEL.name,
                vae=original.study.vae.DIGESTS[original.study.vae.VAE],decoder_checkpoint=original.WEIGHTS,
                boundary_checkpoint=WEIGHTS,decoders=[ARM,SUPPORT[mode],
                    "checked_boundary" if mode=="latent-boundary" else SUPPORT[mode]+"_boundary"])
