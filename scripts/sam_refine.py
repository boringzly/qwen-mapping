"""Frozen SAM 2.1 image segmentation. Inputs are RGB images and the 4B logits alone."""
from pathlib import Path
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from scripts.night import checksum, require

MODEL = Path("/models/sam2.1-hiera-tiny")
REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
HASHES = {"config.json":"860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce",
          "preprocessor_config.json":"6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
          "model.safetensors":"48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7"}
MODES = ("base","edge","object","recover")
WEAK = math.log(.35/.65)


def prompts(z, change):
    """Up to 8 foreground regions and 3 disconnected weak change proposals."""
    h,w = z.shape
    items = []
    for weak in ([False,True] if change else [False]):
        ids,n = ndi.label(z >= (WEAK if weak else 0),structure=np.ones((3,3)))
        sizes = np.bincount(ids.ravel(),minlength=n+1)
        boxes = ndi.find_objects(ids)
        picked = 0
        for k in 1+np.argsort(-sizes[1:],kind="stable"):
            if sizes[k]<16 or picked>=(3 if weak else 8):
                break
            y,x = boxes[k-1]
            region = ids[y,x]==k
            crop = z[y,x]
            if weak and ((crop[region]>=0).any() or sizes[k]>.01*h*w):
                continue
            # A positive point well inside each region, with a slight preference for high logits.
            dist = ndi.distance_transform_edt(np.pad(region,1))[1:-1,1:-1]
            iy,ix = np.unravel_index(np.argmax(np.where(region,dist+.2*crop.clip(-4,4),-np.inf)),region.shape)
            box = [max(0,x.start-3),max(0,y.start-3),min(w,x.stop+3),min(h,y.stop+3)]
            items.append((ids==k,box,[int(x.start+ix),int(y.start+iy)],weak))
            picked += 1
    return items


class FrozenSam:
    def __init__(self):
        from transformers import Sam2Model, Sam2Processor
        require(all(checksum(MODEL/k)==v for k,v in HASHES.items()),"Different SAM checkpoint")
        self.proc = Sam2Processor.from_pretrained(MODEL,local_files_only=True)
        net,info = Sam2Model.from_pretrained(MODEL,local_files_only=True,use_safetensors=True,
                                             output_loading_info=True)
        require(not any(info[k] for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")),
                "Incomplete SAM image weights")
        self.net = net.eval()

    @torch.inference_mode()
    def __call__(self,rgb,items):
        boxes = [v[1] for v in items]
        points = [[v[2]] for v in items]
        x = self.proc(images=Image.fromarray(rgb),input_boxes=[boxes],input_points=[points],
                      input_labels=[[[1]]*len(items)],return_tensors="pt")
        pred = self.net(**{k:x[k] for k in ("pixel_values","input_boxes","input_points","input_labels")},
                        multimask_output=False)
        masks = self.proc.post_process_masks(pred.pred_masks,x["original_sizes"],binarize=False)[0][:,0]
        scores = pred.iou_scores[0,:,0]
        require(masks.shape==(len(items),*rgb.shape[:2]) and scores.shape==(len(items),)
                and torch.isfinite(masks).all() and torch.isfinite(scores).all(),"Invalid SAM output")
        return (masks>0).numpy(),scores.numpy()


def iou(a,b):
    return int((a&b).sum())/max(1,int((a|b).sum()))


def refine(z,images,model):
    """No annotation, class number or split identifier is available to the refinement step."""
    require(len(images) in (1,2) and all(im.shape==(*z.shape,3) for im in images),"Different RGB grids")
    base = z>=0
    items = prompts(z,len(images)==2)
    if not items:
        return {m:base.copy() for m in MODES}, dict(proposed=0,accepted=0,weak=0,restored=0)
    results = [model(im,items) for im in images]
    remove,add,extra = (np.zeros_like(base) for _ in range(3))
    stats = dict(proposed=0,accepted=0,weak=0,restored=0)
    for i,(region,box,point,weak) in enumerate(items):
        # Prefer proposals consistent with the original region on either date.
        ranked = [(iou(region,m[i]),float(s[i]),m[i]) for m,s in results]
        match,score,mask = max(ranked,key=lambda v:v[0]*max(0,v[1]))
        if weak:
            stats["weak"] += 1
            if match>=.5 and score>=.8 and iou(ranked[0][2],ranked[1][2])<=.3:
                extra |= mask & (z>=WEAK)
                stats["restored"] += 1
            continue
        stats["proposed"] += 1
        if match>=.4 and score>=.65:
            stats["accepted"] += 1
            remove |= region
            add |= mask
    obj = (base & ~remove) | add
    # Limit edits to uncertain pixels within four native pixels of the existing outline.
    near = ndi.maximum_filter(base,size=9) & ~ndi.minimum_filter(base,size=9)
    edge = np.where(near & (np.abs(z)<=1.5),obj,base)
    return dict(base=base,edge=edge,object=obj,recover=edge|extra),stats
