"""Optional pixel consensus after automatic Qwen dispatch, on the native RGB grid."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from qwen_rs.change_consensus import reconcile
from qwen_rs.change_islands import preserve
from qwen_rs.change_presence import select as candidate
from qwen_rs.temporal_review import select
from scripts import fusion_change_predict as parent
from scripts.map_data import ROOT, save_png
from scripts.night import checksum, parse, require


BALANCE = ROOT/"cd-balance"
META = "da92d8fb380118fb342e8a1c95b8aded5379593a0aefb744268b2901f17de330"
WEIGHTS = "5019cb959684193a5905e0b181992f92cc14f7ab2deecc825478ae5cd4ddb720"
NAMES = ("joint","match","control","equal")


def load_models():
    meta,ckpt = BALANCE/"inference.json",BALANCE/"step.pt"
    require(checksum(meta)==META and checksum(ckpt)==WEIGHTS and parse(meta)["weights"]==WEIGHTS,
            "Unexpected continuation")
    net = parent.study.TemporalFusion
    state = torch.load(ckpt,map_location="cpu",weights_only=True)
    require(state["step"]==parse(meta)["steps"]==3300 and state["config"]==parse(meta)["plan"] and
            parse(meta)["plan"]==checksum(BALANCE/"plan.json"), "Incomplete temporal continuation")
    models = dict(joint=parent.load_model())
    match = torch.load(parent.study.OUT/"epoch.pt",map_location="cpu",weights_only=True)["models"]["match"]
    for name in NAMES[1:]:
        m = net("match" if name=="match" else "joint").to(memory_format=torch.channels_last)
        m.load_state_dict(match if name=="match" else state["models"][name],strict=True)
        models[name] = m.eval().requires_grad_(False)
    return models


@torch.inference_mode()
def proposals(images):
    study = parent.study
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        nets = load_models()
        z = study.base.cache.encode(study.base.cache.aligned.encoder(),images)
        v = study.vision.encode(study.vision.visual.encoder(),images)
        x = study.inputs(*[torch.from_numpy(a)[None] for a in (np.stack(images),z,v)])
        masks = {}
        for k,m in nets.items():
            scores = m(*x["match" if k=="match" else "joint"])
            require(torch.isfinite(scores).all(), "Non-finite temporal prediction")
            out = F.interpolate(scores,images[0].shape[:2],mode="bilinear",align_corners=False)
            masks[k] = (out[0,0]>=0).numpy()
        return masks
    finally:
        torch.set_num_threads(threads)


def review(q_area,original,control,equal):
    if any(m.ndim!=2 or m.dtype!=np.bool_ or m.shape!=original.shape for m in (original,control,equal)):
        raise ValueError("Expected aligned binary predictions")
    counts = [int(v.sum()) for v in (original,control,equal)]
    i = int(candidate(q_area,*counts,original.size)["shrink"])
    if not i or counts[i]<=original.size//100:
        return original,0
    proposal,other = (control,equal) if i==1 else (equal,control)
    limited = preserve(original,proposal)["bounded"]
    return reconcile(original,limited,other)["vote"],i


def predict(images,folder):
    require(parent.original.supported(images),"Expected native aligned RGB images")
    with Image.open(folder/"mask.png") as img:
        raw = np.asarray(img)
    require(raw.shape==images[0].shape[:2] and np.isin(raw,[0,255]).all(),"Wrong Qwen prediction")
    masks = proposals(images)
    q = raw>0
    prior,i = select("compact",q,masks["joint"],masks["match"])
    output,j = review(int(q.sum()),prior,masks["control"],masks["equal"])
    files = {k:"mask-"+k+".png" for k in NAMES}
    for k in NAMES:
        save_png(folder/files[k],masks[k].astype(np.uint8)*255)
    selected = "mask-consensus.png"
    save_png(folder/selected,output.astype(np.uint8)*255)
    diff = "consensus-difference.png"
    save_png(folder/diff,parent.original.disagreement(prior,output))
    return dict(route="temporal-consensus",selected=selected,proposals=files,
                prior=("mask.png",files["joint"],files["match"])[i],comparison=diff,original="mask.png",
                candidate=("unchanged","control","equal")[j],policy="vote",threshold=.5,
                specialist=parent.WEIGHTS,continuation=WEIGHTS,changed=int((output!=prior).sum()),
                qwen_pixels=int(q.sum()),prior_pixels=int(prior.sum()),selected_pixels=int(output.sum()))
