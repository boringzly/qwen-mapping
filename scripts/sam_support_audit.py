"""Count training positions with nonzero SAM supervision under both real instructions."""
from collections import Counter
from pathlib import Path

import torch

from qwen_rs.data import Instructions, read_target
from qwen_rs.landcover import LABELS
from qwen_rs.map_supervision import MapSupervision, teacher_loss
from scripts.map_data import DATA, DIGEST, ROOT, key, training, validation, write
from scripts.map_sam import DEST, COUNT, PARTS, protocol
from scripts.night import checksum, parse, require
from scripts.scale import PAIRS_TRAIN, UNITS


def active_pixels(sample):
    # Probe only the additional loss with zero native-resolution logits. No model or update.
    a = torch.zeros_like(sample["target"],requires_grad=True)
    b = torch.zeros_like(sample["paired_target"],requires_grad=True)
    loss = teacher_loss(dict(output=a,paired=dict(output=b)),sample)
    grads = torch.cat(torch.autograd.grad(loss,(a,b)))
    selected = grads!=0
    gold = torch.cat([sample["target"],sample["paired_target"]])
    require(torch.isfinite(grads).all() and not (selected & (gold<0)).any() and
            not (selected & ~sample["sam_agree"].bool()).any() and
            torch.equal(grads<0,selected & (gold>0)), "Unexpected auxiliary loss support")
    return selected


def audit():
    tr = training("land")
    validation("land",tr)
    checked = parse(DEST/"checked.json")
    require(checked["plan"]==protocol()==parse(DEST/"plan.json"), "Teacher generation changed")
    teacher = MapSupervision(ROOT,"sam",DIGEST,.3)
    records = teacher.index["teacher"]
    for j in range(PARTS):
        expected = {key(r):records[key(r)] for r in tr[j:COUNT:PARTS]}
        require(parse(DEST/f"worker{j}.json")==expected, "Changed teacher shard")
    ds = Instructions(DATA,"train",768,True)
    require(ds.pair_queries(42,4)==PAIRS_TRAIN and len(ds)==UNITS, "Training plan changed")
    support = Counter()
    classes = {k:Counter() for k in LABELS[1:]}
    seen = set()
    for indices in ds.units:
        rows = [ds.items[i][0] for i in indices]
        if rows[0]["dataset"]!="land-cover-v2":
            continue
        k = key(rows[0])
        if k not in records:
            continue
        require(k not in seen and len(rows)==2 and rows[0]["mask"]==rows[1]["mask"] and
                rows[0]["foreground"]!=rows[1]["foreground"], "Unpaired instruction")
        seen.add(k)
        a,b = [read_target(DATA,r,"default",tuple(r["size"])) for r in rows]
        sample = dict(target=a,paired_target=b)
        teacher.attach(sample,rows)
        count = int(sample["sam_agree"].sum())
        require(count==records[k]["pixels"], "Evidence count changed")
        active = active_pixels(sample)
        support.update(tiles=1,nonempty=int(count>0),pixels=count,used_tiles=int(active.any()),
                       distinct_pixels=int(active.any(0).sum()),both_pixels=int(active.all(0).sum()),
                       proposed=records[k]["proposed"],accepted=records[k]["accepted"])
        for row,sel in zip(rows,active,strict=True):
            c = LABELS[row["foreground"]]
            require(c==row["query"], "Taxonomy drift")
            classes[c].update(queries=1,active=int(sel.any()),pixels=int(sel.sum()))
        if len(seen)%512==0:
            print("Checked",len(seen),flush=True)
    require(seen==set(records) and all(checked[k]==support[k] for k in ("nonempty","pixels","accepted","proposed"))
            and sum(x["queries"] for x in classes.values())==2*COUNT and
            sum(x["pixels"] for x in classes.values())==support["distinct_pixels"]+support["both_pixels"],
            "Coverage totals disagree")
    return dict(train=DIGEST,teacher=checked["sha"],support=support,classes=classes,
                code={k:checksum(Path(k)) for k in ("scripts/sam_support_audit.py","qwen_rs/map_supervision.py")})


if __name__=="__main__":
    torch.set_num_threads(2)
    result = audit()
    write(ROOT/"sam-support.json",result)
    print(result,flush=True)
