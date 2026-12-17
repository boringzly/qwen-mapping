"""Native-pixel diagnostics. Predictions are fixed before using any targets."""
from collections import Counter

import torch
from torch.nn import functional as F


def boundaries(mask, valid):
    """Both pixels incident to a 4-connected transition, ignoring NoData and exterior."""
    edges = torch.zeros_like(mask)
    dy = (mask[1:] != mask[:-1]) & valid[1:] & valid[:-1]
    dx = (mask[:, 1:] != mask[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    edges[1:] |= dy
    edges[:-1] |= dy
    edges[:, 1:] |= dx
    edges[:, :-1] |= dx
    return edges


def edge_counts(mask, gold, valid):
    a, b = boundaries(mask, valid), boundaries(gold, valid)
    near_b, near_a = F.max_pool2d(torch.stack([b, a]).float()[None], 5, 1, 2)[0].bool()
    tp, p, tr, r = torch.stack([(a & near_b).sum(), a.sum(), (b & near_a).sum(), b.sum()]).tolist()
    return Counter(pred_hit=tp, pred_edges=p, gold_hit=tr, gold_edges=r)


def small_counts(truth, matched):
    small = {i for i, (x1, y1, x2, y2) in enumerate(truth) if (x2-x1)*(y2-y1) <= 32**2}
    return Counter(small=len(small), small_hit=len(small.intersection(matched)))


def scores(counts):
    result = dict(counts)
    if "gold_edges" in counts:
        p = counts["pred_hit"] / max(1, counts["pred_edges"])
        r = counts["gold_hit"] / max(1, counts["gold_edges"])
        result.update(boundary_precision=p, boundary_recall=r, boundary_f1=2*p*r/(p+r) if p+r else 0.)
    if counts.get("small"):
        result["small_recall"] = counts["small_hit"] / counts["small"]
    return result
