"""Optional supervised FLUX.2 VAE map generation, with a separate semantic comparison."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import maximum_filter

from qwen_rs.latent_projection import RADIUS,COLOR_RADIUS

from scripts import land_latent as study
from scripts.map_data import PALETTE,LABELS,paint,save_png
from scripts.night import checksum,parse,require


PLAN="0582a6f2a7badc8dd74f6c5cbd5810a64cf0d0fac3aedb5a5d0e84e19a09f01d"
WEIGHTS="9ba345c08a23726b216d3a09a33ffda07c0983dea6570981c62af5dc6156a1de"


def load_model():
    path=study.OUT/"epoch.pt"
    require(checksum(path)==WEIGHTS and checksum(study.OUT/"plan.json")==PLAN and
            parse(study.OUT/"inference.json")==dict(weights=WEIGHTS,plan=PLAN),"Unknown map generator")
    state=torch.load(path,map_location="cpu",weights_only=True)
    require(state["plan"]==parse(study.OUT/"plan.json") and state["epoch"]==study.EPOCHS,"Incomplete generator")
    # Read the trained model's own palette codes. No training images, feature caches or labels.
    model=study.LatentMap(study.parent.parent.Pyramid(),state["model"]["anchors"])
    model=model.to(memory_format=torch.channels_last)
    model.load_state_dict(state["model"],strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def generate(image):
    require(image.dtype==np.uint8 and image.shape==(512,512,3),"Expected one native RGB tile")
    before=torch.get_num_threads()
    try:
        torch.set_num_threads(study.cache.THREADS)
        net=load_model()
        codec,vision=study.vae.encoder(),study.fusion.visual.encoder()
        x=torch.from_numpy(np.ascontiguousarray(image))[None].permute(0,3,1,2).float()/127.5-1
        z=study.vae.encode(codec,x).half().float()
        q=torch.from_numpy(study.fusion.visual.encode(vision,x))[None].float().contiguous(
            memory_format=torch.channels_last)
        logits,base,delta=net(x,z,q)
        require(torch.isfinite(logits).all(),"Invalid class scores")
        semantic=F.interpolate(logits,(512,512),mode="bilinear",align_corners=False)[0].argmax(0)
        return semantic.byte().numpy(),study.cache.decode(codec,base+delta)
    finally:
        torch.set_num_threads(before)


def combine(semantic,code,near):
    """Keep the classification if a generated label is locally absent or far from the legend."""
    require(semantic.shape==code.shape==near.shape and near.dtype==np.bool_,"Different prediction grids")
    accepted=np.zeros_like(near)
    for k in range(len(LABELS)):
        local=maximum_filter(semantic==k,size=2*RADIUS+1,mode="constant",cval=0)
        accepted|=near&local&(code==k)
    return np.where(accepted,code,semantic)


def predict(image,label,folder):
    require(label in range(1,len(LABELS)),"Unknown label")
    semantic,raw=generate(image)
    code,near=study.cache.colors(raw)
    joint=combine(semantic,code,near)
    files=dict(raw="map-generated-rgb.png",class_ids="map-generated-classes.png",
               color_map="map-generated-legend.png",selected="mask-latent.png",
               semantic_classes="map-semantic-classes.png",semantic_colors="map-semantic-legend.png",
               semantic_mask="mask-semantic.png",joint_classes="map-checked-classes.png",
               joint_colors="map-checked-legend.png",joint_mask="mask-checked.png")
    for k,data in (("raw",raw),("class_ids",code),("color_map",paint(code)),
                   ("selected",(code==label).astype(np.uint8)*255),("semantic_classes",semantic),
                   ("semantic_colors",paint(semantic)),("semantic_mask",(semantic==label).astype(np.uint8)*255),
                   ("joint_classes",joint),("joint_colors",paint(joint)),
                   ("joint_mask",(joint==label).astype(np.uint8)*255)):
        save_png(folder/files[k],data)
    return dict(**files,route="latent-map",original="mask.png",query=LABELS[label],label=label,
                classes=list(LABELS),palette=PALETTE.tolist(),foreground=int((code==label).sum()),
                near_palette_pixels=int(near.sum()),pixels=int(code.size),changed=int((code!=semantic).sum()),
                vision=study.fusion.visual.MODEL.name,vae=study.vae.DIGESTS[study.vae.VAE],
                joint_changed=int((joint!=semantic).sum()),local_radius=RADIUS,color_radius=COLOR_RADIUS,
                decoder_checkpoint=WEIGHTS,decoders=["generated","semantic","strict"])
