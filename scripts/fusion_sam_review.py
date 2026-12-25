"""Audit frozen SAM edits and measure the error budget reachable by local corrections."""
from collections import Counter, defaultdict
import contextlib
import io
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from scipy.ndimage import maximum_filter
import torch

from scripts import fusion_sam as sam, land_detail_audit as audit
from scripts.map_data import LABELS, ROOT, SAT, key, target, write
from scripts.night import checksum, parse, require

PLAN = "6727a0ac3dde32bb897156b97c20d15be9d0cb09f7ce083afc6e86c877b20a32"
RADII = (2,4,8,16)
PATH = ROOT/"fusion-sam-review.json"


def counts(pred,gold,valid,radius):
    """Bound even a perfect edit constrained to classes in the source neighborhood."""
    hit = pred & gold
    fp = pred & ~gold & valid
    fn = ~pred & gold
    width = 2*radius+1
    removable = fp & maximum_filter(~pred,size=width,mode="constant",cval=0)
    recoverable = fn & maximum_filter(pred,size=width,mode="constant",cval=0)
    return Counter(tp=int(hit.sum()),fp=int(fp.sum()),fn=int(fn.sum()),
                   can_remove=int(removable.sum()),can_recover=int(recoverable.sum()))


def budget(c):
    t,f,n = (c[k] for k in ("tp","fp","fn"))
    return dict(c,iou=t/(t+f+n),ceiling=(t+c["can_recover"])/(t+n+f-c["can_remove"]))


def replay(rows,tiles,index,plan):
    """Recompute the exact gallery, comparisons and source index without replacing live files."""
    require(plan==PLAN,"Different SAM protocol")
    with tempfile.TemporaryDirectory() as d:
        def save(path,value):
            dest = Path(d)/path.name
            write(dest,value)
            require(checksum(path)==checksum(dest),"Replayed artifact mismatch")
        with patch.object(sam,"write",save),patch.object(audit,"write",save),contextlib.redirect_stdout(io.StringIO()):
            sam.score(rows,tiles,index,plan)
        require({p.name for p in Path(d).iterdir()}=={"audit.json","private-gallery.json","index.json"},
                "Incomplete replay")


def analyze():
    torch.set_num_threads(2)
    rows,tiles,index,plan = sam.setup()
    replay(rows,tiles,index,plan)
    summary = parse(sam.OUT/"audit.json")
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    by_radius = {r:defaultdict(Counter) for r in RADII}
    edits = {k:Counter() for k in sam.ARMS}
    changes = {k:defaultdict(Counter) for k in sam.ARMS}
    for tile,queries in groups.items():
        sam.guard()
        source = sam.load(sam.BASE/"joint"/(tile+".png"),index["joint"+tile])
        maps,_ = sam.read(tile,index,plan,source)
        y = target(SAT,queries[0])
        valid = y!=255
        for k,p in maps.items():
            diff = (p!=source) & valid
            edits[k].update(changed=int(diff.sum()),corrected=int((diff & (p==y)).sum()),
                            damaged=int((diff & (source==y)).sum()),all=int((p!=source).sum()))
        for row in queries:
            c = row["foreground"]
            original,gold = source==c,y==c
            for radius in RADII:
                by_radius[radius][c].update(counts(original,gold,valid,radius))
            for k,p in maps.items():
                new = p==c
                diff = (original!=new)&valid
                changes[k][LABELS[c]].update(corrected=int((diff & (new==gold)).sum()),
                                              damaged=int((diff & (original==gold)).sum()))
    bounds = {}
    for radius,stats in by_radius.items():
        classes = {LABELS[c]:budget(stats[c]) for c in range(1,11)}
        for label,v in classes.items():
            old = summary["rows"]["joint"]["counts"][label]
            require(all(old[k]==v[k] for k in ("tp","fp","fn")),"Changed mask totals")
        bounds[str(radius)] = dict(classes=classes,seven=float(np.mean([classes[c]["ceiling"] for c in LABELS[1:8]])))
    for k in sam.ARMS:
        require(summary["edits"][k]==edits[k]["all"],"Different edit total")
        for label,c in changes[k].items():
            a = summary["rows"]["joint"]["counts"][label]
            b = summary["rows"][k]["counts"][label]
            require(b["fp"]+b["fn"]==a["fp"]+a["fn"]+c["damaged"]-c["corrected"] and
                    b["tp"]/(b["tp"]+b["fp"]+b["fn"])<=bounds["4"]["classes"][label]["ceiling"],
                    "Unexpected correction")
    return dict(audit=checksum(sam.OUT/"audit.json"),plan=plan,unique=len(groups),n=len(rows),
                dense_edits=edits,requested_edits=changes,bounds=bounds)


if __name__=="__main__":
    result = analyze()
    if not PATH.exists():
        write(PATH,result)
    require(parse(PATH)==result,"Changed review")
    print("Verified SAM review",result["audit"],checksum(PATH))
