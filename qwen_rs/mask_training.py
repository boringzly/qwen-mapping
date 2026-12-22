"""Optional training-only objectives and paired RGB transforms for dense interpretation."""
import hashlib

import torch
from torch.nn import functional as F

MASK_FLAGS = ("land_d4", "date_jitter")
MASK_WEIGHTS = ("land_exclusion", "land_contour", "land_sides", "change_tversky", "change_rescue",
                "change_guard", "tile_overlap")


def transform(x, code):
    if code & 4:
        x = x.flip(-1)
    return torch.rot90(x, code % 4, (-2,-1)).contiguous()


def augment(sample, settings):
    """Same sampled geometry for all resolutions and labels, stable across workers and resume."""
    land = settings.get("land_d4") and sample["source"] == "land-cover-v2" and sample["task"] == "segment"
    change = settings.get("date_jitter") and sample["task"] == "change"
    if not (land or change):
        return sample
    key = hashlib.sha256(f'{settings["seed"]}/{sample["id"]}'.encode()).digest()
    out = sample.copy()
    if land:
        for k in ("images","native","target","paired_target","nir"):
            if k in sample:
                out[k] = transform(sample[k],key[0])
        if key[0] % 2:
            out["size"] = sample["size"][::-1]
    elif key[0] & 1:
        # One date only. Apply the same RGB gain and offset to global and native views.
        date = key[1] % 2
        gain = .92 + .16*key[2]/255
        offset = -6 + 12*key[3]/255
        for k in ("images","native"):
            if k in sample:
                x = sample[k].clone()
                pixels = (x[date].float()+1)*127.5 if k == "images" else x[date].float()
                rgb = (pixels*gain+offset).clamp(0,255).round()
                x[date] = rgb/127.5-1 if k == "images" else rgb.to(x.dtype)
                out[k] = x
    return out


def resize(logits, target):
    return F.interpolate(logits.float(),target.shape[-2:],mode="bilinear",align_corners=False)


def exclusion(a,b,ta,tb):
    """On an unambiguous class pixel, penalize foreground from the other query."""
    def error(logits,mask):
        return (F.softplus(resize(logits,mask))*mask).sum()/mask.sum().clamp_min(1)
    return .5*(error(a,(tb>0)&(ta==0))+error(b,(ta>0)&(tb==0)))


def boundary_dice(logits, target):
    """Soft morphological gradient at the original resolution, excluding NoData neighborhoods."""
    def edges(x):
        return F.max_pool2d(x,3,1,1)+F.max_pool2d(-x,3,1,1)
    valid = F.max_pool2d((target < 0).float(),3,1,1)==0
    truth = edges((target>0).float())*valid
    pred = edges(resize(logits,target).sigmoid())*valid
    return (truth.sum()>0)*(1-(2*(pred*truth).sum()+1)/(pred.sum()+truth.sum()+1))


def change_tversky(logits, target):
    """Extra positive-pair loss, with a larger penalty for excess predicted area."""
    p = resize(logits,target).sigmoid()
    gold = target>0
    tp = (p*gold).sum()
    fp = (p*(target==0)).sum()
    fn = ((1-p)*gold).sum()
    return gold.any()*(1-(tp+1)/(tp+.7*fp+.3*fn+1))


def side_bands(target):
    """Chebyshev distance 3..6 from the opposite class. Do not extend a label across NoData."""
    planes = torch.cat((target==0,target>0,target<0),1).float()
    near = F.max_pool2d(planes[:,:2],5,1,2)
    far = F.max_pool2d(planes,13,1,6)
    rings = (far[:,:2]>near) & (far[:,2:]==0)
    return rings[:,:1] & (target>0),rings[:,1:] & (target==0)


def land_sides(logits,target):
    """Average sides separately. Do not shrink thin features without a supported interior."""
    inside,outside = side_bands(target)
    z = resize(logits,target)
    def mean_error(values,region):
        return (F.softplus(values)*region).sum()/region.sum().clamp_min(1)
    return (inside.any() & outside.any()) * (.4*mean_error(-z,inside)+.6*mean_error(z,outside))


def local_change(logits, target, rescue, guard):
    """Supervise local hits inside small changes and hard negatives beyond a 2-pixel margin."""
    z = resize(logits,target)
    gold = target>0
    count = gold.sum()
    small = (count>0) & (100*count <= (target>=0).sum())
    # One strong true-positive response per local patch suffices for this *auxiliary* term.
    # Mask before pooling so nearby false positives cannot satisfy a hit.
    hits = F.max_pool2d(z.masked_fill(~gold,-torch.inf),5,1,2)
    missed = F.softplus(-hits.masked_fill(~gold,0.))
    positive = (missed*gold).sum()/count.clamp_min(1)
    # Avoid uncertain registration at object edges. On empty pairs keep a low-weight guard.
    safe = F.max_pool2d((target!=0).float(),5,1,2)==0
    k = max(1,z.numel()//200)
    hard = z.masked_fill(~safe,-torch.inf).flatten().topk(k,sorted=False).values
    return rescue*small*positive + guard*F.softplus(hard).mean()


def tile_overlap(logits, target, side=32):
    """Per positive window Tversky error plus mean response on hard background windows.

    One query per call. Sum *pixel* intersections before pooling to prevent a
    displaced prediction with the correct area from satisfying the objective.
    """
    p = resize(logits, target).sigmoid()
    gold, background = (target > 0).float(), (target == 0).float()
    cells = F.avg_pool2d(torch.cat((p*gold, p*background, gold, background), dim=1),
                         side, stride=side, ceil_mode=True, divisor_override=1)
    hit, extra, area, negatives = cells.chunk(4, dim=1)
    positive = area > 0
    error = .6*extra + .4*(area-hit)
    local = (error/(hit+error+1.) * positive).sum()/positive.sum().clamp_min(1)
    # Zero-fill the fixed budget when there are fewer eligible windows. Exclude
    # partial background slivers at NoData borders from hard negative selection.
    valid_bg = (~positive) & (negatives >= side*side/2)
    response = (extra/negatives.clamp_min(1)).masked_fill(~valid_bg, 0.)
    k = max(1, response.numel()//20)
    hard = response.flatten().topk(k, sorted=False).values.mean()
    return local + .5*hard


def extra_loss(pred, sample, settings):
    loss = 0.
    if sample["task"] == "change" and settings.get("change_tversky"):
        loss = settings["change_tversky"]*change_tversky(pred["output"],sample["target"])
    if sample["task"] == "change" and (settings.get("change_rescue") or settings.get("change_guard")):
        loss = loss + local_change(pred["output"], sample["target"], settings.get("change_rescue",0.),
                                   settings.get("change_guard",0.))
    if sample["task"] == "segment" and sample["source"] == "land-cover-v2":
        a,ta = pred["output"],sample["target"]
        if settings.get("land_contour"):
            loss = settings["land_contour"]*boundary_dice(a,ta)
        if settings.get("land_sides"):
            loss = loss + settings["land_sides"]*land_sides(a,ta)
        if "paired" in pred:
            b,tb = pred["paired"]["output"],sample["paired_target"]
            if settings.get("land_contour"):
                loss = loss + settings["land_contour"]*boundary_dice(b,tb)
            if settings.get("land_sides"):
                loss = loss + settings["land_sides"]*land_sides(b,tb)
            if settings.get("land_exclusion"):
                loss = loss + settings["land_exclusion"]*exclusion(a,b,ta,tb)
    weight = settings.get("tile_overlap", 0.)
    land = sample["task"] == "segment" and sample["source"] == "land-cover-v2"
    if weight and (land or sample["task"] == "change"):
        loss = loss + weight*tile_overlap(pred["output"], sample["target"])
        if land and "paired" in pred:
            loss = loss + weight*tile_overlap(pred["paired"]["output"], sample["paired_target"])
    return loss
