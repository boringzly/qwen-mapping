"""Explicit external expert mode. Preserve the original 4B output and log all routing decisions."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from qwen_rs.experts import consensus, land_query
from qwen_rs.landcover import LABELS
from scripts.map_data import paint, save_png


CODE_MODES = ("latent-boundary","sam-flux","sam-flux-centered")


def check_reference(z,sam,code,valid,label,reference_codes):
    """Veto maps that reproduce the training illustration, even when their colors are valid."""
    if code.shape!=reference_codes.shape:
        raise ValueError("Different reference grid")
    mask,stats=consensus(z,sam,code,valid,label)
    match=float((code==reference_codes).mean())
    stats.update(reference_match=match,copy_veto=match>=.80)
    if stats["copy_veto"]:
        stats.update(accepted=False,flips=0)
        mask=z>=0
    return mask,stats


def route(task,prompt,shape,mode):
    if mode in ("auto","auto-review","auto-fusion","auto-compact","auto-paths","auto-generated","auto-consensus"):
        from qwen_rs.auto_experts import decide
        return decide(task,prompt,[shape]*(2 if task=="change" else 1))[:2]
    if task=="detect":
        return "boxes",None
    if mode in ("temporal","temporal-small"):
        if task=="change" and shape in ((512,512),(1024,1024)):
            return mode,None
        return "unsupported",None
    fixed = mode in ("aligned","fusion","vote","pyramid","support","sam-land","sam-centered",
                     "latent-map",*CODE_MODES)
    if fixed and (task!="segment" or shape!=(512,512) or
                            any(s in prompt for s in ("非","除","不","以外","之外","反选","背景"))):
        return "unsupported",None
    if task=="change":
        return "change_review",None
    text=prompt.replace("水体","水域").replace("农田","耕地").replace("温室","大棚")
    try:
        label=land_query(text)
    except ValueError:
        return "unsupported",None
    if fixed:
        return mode,label
    if mode=="sam" or shape!=(512,512):
        return "border_review",label
    return "joint",label


@torch.inference_mode()
def experts(pred,inputs,prompt,folder,mode):
    if mode in ("auto","auto-review","auto-fusion","auto-compact","auto-paths","auto-generated","auto-consensus"):
        from qwen_rs.auto_experts import LAND, TEMPORAL, decide
        shapes = [tuple(image.shape[-2:]) for image in inputs.get("native",())]
        choice,label,reason = decide(pred["task"],prompt,shapes)
        if choice in (LAND,TEMPORAL):
            images = [v.permute(1,2,0).contiguous().cpu().numpy() for v in inputs["native"]]
            if choice==LAND and mode in ("auto-generated","auto-consensus"):
                from scripts.generated_land_predict import predict
                info = predict(images[0],label,folder)
            elif choice==LAND and mode=="auto-paths":
                from scripts.path_land_predict import predict
                info = predict(images[0],label,folder)
            elif choice==LAND:
                from scripts.code_predict import predict
                info = predict(images[0],label,folder,choice)
            elif mode=="auto-consensus":
                from scripts.consensus_change_predict import predict
                info = predict(images,folder)
            elif mode in ("auto-compact","auto-paths","auto-generated"):
                from scripts.compact_change_predict import predict
                info = predict(images,folder)
            elif mode=="auto-fusion":
                from scripts.fusion_change_predict import predict
                info = predict(images,folder)
            else:
                from scripts.temporal_predict import predict
                info = predict(images,folder,select_small=True)
                if mode=="auto-review":
                    from scripts.change_second import reconsider
                    info = reconsider(info,images,folder)
        else:
            info = dict(route=choice,selected="boxes" if choice=="boxes" else "mask.png")
        info.update(requested=mode,reason=reason,original="boxes" if pred["task"]=="detect" else "mask.png")
        return info
    if pred["task"]=="detect":
        return dict(route="boxes",selected="boxes")
    images=[v.permute(1,2,0).contiguous().cpu().numpy() for v in inputs["native"]]
    shape=images[0].shape[:2]
    selected,label=route(pred["task"],prompt,shape,mode)
    info=dict(route=selected,selected="mask.png")
    if selected=="unsupported":
        return info
    if selected in ("temporal","temporal-small"):
        from scripts.temporal_predict import predict
        return predict(images,folder,select_small=selected=="temporal-small")
    if selected in ("fusion","vote","pyramid","support","sam-land","sam-centered","latent-map",*CODE_MODES):
        if len(images)!=1:
            return dict(route="unsupported",selected="mask.png")
        if selected in CODE_MODES:
            from scripts.code_predict import predict
            return predict(images[0],label,folder,selected)
        if selected=="latent-map":
            from scripts.latent_predict import predict
            return predict(images[0],label,folder)
        if selected=="sam-centered":
            from scripts.centered_land_predict import predict
            return predict(images[0],label,folder)
        if selected=="sam-land":
            from scripts.sam_land_predict import predict
            return predict(images[0],label,folder)
        if selected=="pyramid":
            from scripts.pyramid_predict import predict
            return predict(images[0],label,folder)
        if selected=="support":
            from scripts.support_predict import predict
            return predict(images[0],label,folder)
        from scripts.fusion_predict import predict
        return predict(images[0],label,folder,selected)
    if selected=="aligned":
        from scripts.aligned_predict import predict
        return predict(images[0],label,folder)
    from scripts.sam31 import Sam31,WEIGHT
    z=F.interpolate(pred["output"].float(),shape,mode="bilinear",align_corners=False)[0,0].cpu().numpy()
    term=LABELS[label] if label else prompt
    masks,stats=Sam31().infer(z,images,term)
    save_png(folder/"mask-sam.png",masks["edge"].astype(np.uint8)*255)
    info.update(sam=WEIGHT,sam_mask="mask-sam.png",sam_stats=stats)
    # The change pilot did not support promoting SAM corrections into the default output.
    if selected!="joint":
        return info
    from scripts.map_flux import FluxMaps, REVISION, reference, colors
    refid,example=reference()
    raw=FluxMaps().generate(images[0],example)
    code,valid=colors(raw)
    ref_code,_=colors(np.asarray(example[1]))
    mask,agreement=check_reference(z,masks["edge"],code,valid,label,ref_code)
    save_png(folder/"map-generated.png",raw)
    save_png(folder/"map-classes.png",code)
    save_png(folder/"map-legend.png",paint(code))
    save_png(folder/"map-color-valid.png",valid.astype(np.uint8)*255)
    save_png(folder/"mask-joint.png",mask.astype(np.uint8)*255)
    info.update(flux=REVISION,reference=refid,query=term,classes=list(LABELS),agreement=agreement,
                class_ids="map-classes.png",palette_coverage=float(valid.mean()),joint_mask="mask-joint.png")
    if agreement["flips"]:
        info["selected"]="mask-joint.png"
    return info
