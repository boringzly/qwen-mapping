"""Single-query, anchor-free detector. Labels and decoded boxes use original pixel edges."""
import torch
from torch.nn import functional as F
from torchvision.ops import nms


def encode(boxes, size, shape, device):
    w, h = size
    rows, cols = shape
    centers = torch.zeros(rows, cols, device=device)
    regression = torch.zeros(4, rows, cols, device=device)
    # Keep the smaller box when two objects share the same output cell.
    for x1, y1, x2, y2 in sorted(boxes, key=lambda b: -(b[2]-b[0])*(b[3]-b[1])):
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError("Out-of-range xyxy box")
        cx, cy = (x1+x2)*cols/(2*w), (y1+y2)*rows/(2*h)
        i, j = int(cx), int(cy)
        bw, bh = (x2-x1)/w, (y2-y1)/h
        radius = min(12, int(min(bw*cols, bh*rows)/4))
        x = torch.arange(max(0, i-radius), min(cols, i+radius+1), device=device)
        y = torch.arange(max(0, j-radius), min(rows, j+radius+1), device=device)
        dist2 = (y[:, None]-j).square() + (x-i).square()
        heat = torch.exp(-dist2 / (2*((2*radius+1)/6)**2))
        patch = centers[max(0, j-radius):j+radius+1, max(0, i-radius):i+radius+1]
        patch.copy_(torch.maximum(patch, heat))
        regression[:, j, i] = regression.new_tensor([cx-i, cy-j, bw, bh])
    return centers, regression


def center_giou(pred, target, pos):
    """Sum 1-GIoU at occupied cells in normalized image coordinates."""
    rows, cols = pos.shape
    scale = pred.new_tensor([cols, rows])
    # The integer grid translation cancels for a matched pair of centers.
    def corners(values):
        offset, extent = values.permute(1, 2, 0)[pos].split(2, dim=-1)
        center = offset / scale
        return center - extent * .5, center + extent * .5

    lo, hi = corners(pred)
    gt_lo, gt_hi = corners(target)
    inter = (torch.minimum(hi, gt_hi) - torch.maximum(lo, gt_lo)).clamp_min(0).prod(-1)
    union = (hi-lo).prod(-1) + (gt_hi-gt_lo).prod(-1) - inter
    enclosing = (torch.maximum(hi, gt_hi) - torch.minimum(lo, gt_lo)).prod(-1)
    return (1 - inter / union.clamp_min(1e-9)
            + (enclosing - union).clamp_min(0) / enclosing.clamp_min(1e-9)).sum()


def loss(output, boxes, size, iou_weight=0., center_weight=1., focus_weight=0.):
    center, target = encode(boxes, size, output.shape[-2:], output.device)
    z = output[0, 0]
    p = z.sigmoid()
    pos = center.eq(1)
    focal = torch.where(pos, -center_weight*(1-p).square()*F.logsigmoid(z),
                        -(1-center).pow(4)*p.square()*F.logsigmoid(-z))
    pred = output[0, 1:].sigmoid()
    reg = (pred-target).abs() * pos
    total = focal.sum() + reg[:2].sum() + 5*reg[2:].sum()
    if iou_weight and boxes:
        total = total + iou_weight * center_giou(pred, target, pos)
    if focus_weight and boxes:
        small = pos & (target[2] * target[3] * (size[0] * size[1]) <= 32**2)
        extra = ((focal + reg[:2].sum(0) + 5*reg[2:].sum(0)) * small).sum()
        if iou_weight:
            extra = extra + iou_weight * center_giou(pred, target, small)
        total = total + focus_weight * extra
    return total / pos.sum().clamp_min(1)


def candidates(output, size, threshold, small_only=False):
    width, height = size
    _, _, h, w = output.shape
    heat = output[0, :1].sigmoid()
    peak = (heat == F.max_pool2d(heat, 3, stride=1, padding=1)) & (heat >= threshold)
    y, x = torch.where(peak[0])
    score = heat[0, y, x]
    dx, dy, bw, bh = output[0, 1:, y, x].sigmoid()
    cx, cy = (x+dx)/w, (y+dy)/h
    boxes = torch.stack((cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2), dim=1).clamp(0, 1)
    boxes *= boxes.new_tensor([width, height, width, height])
    extents = boxes[:, 2:] - boxes[:, :2]
    valid = (extents > 0).all(-1)
    if small_only:
        valid &= extents.prod(-1) <= 32**2
    return boxes[valid], score[valid]


@torch.no_grad()
def decode(output, size, threshold=.3, nms_iou=.5, limit=300, *, small=None):
    boxes, score = candidates(output, size, threshold)
    if small is not None:
        extra, confidence = candidates(small, size, threshold, small_only=True)
        boxes, score = torch.cat((boxes, extra)), torch.cat((score, confidence))
    if len(score) == 0:
        return []
    keep = nms(boxes, score, nms_iou)[:limit]
    return [{"xyxy": b, "score": s} for b, s in zip(boxes[keep].tolist(), score[keep].tolist())]
