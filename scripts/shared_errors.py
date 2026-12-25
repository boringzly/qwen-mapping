"""Cross-model failure counts on the fixed A validation sets. No IDs or predictions are exported."""
import argparse
import json

import numpy as np

from scripts import atlas, balance, cascade, detail, query, rescue, zoom
from scripts.extension_eval import LABELS
from scripts.extension_scores import masks
from scripts.night import checksum, parse, require
from scripts.night_analysis import load_cases
from scripts.overnight import FOCUS
from scripts.weekend_report import read_phase
from scripts.zoom_data import DIGESTS


def cohort(through):
    studies = [atlas, detail, rescue, balance, cascade, query]
    folders = {}
    for module in studies:
        for name in module.JOBS:
            if name.endswith("77") or (module is balance and name == "weak_local"):
                continue
            folders[module.ROOT.name+"/"+name] = module.ROOT/name
        if module is through:
            break
    return folders


def persistent(counts, positive, area):
    """For each pair, count failures shared by every model. Use integer comparisons at ties."""
    tp, fp, fn = counts.transpose(2, 0, 1)
    require((counts >= 0).all() and (tp+fn == positive[:, None]).all()
            and (tp+fp+fn <= area[:, None]).all(), "Invalid pixel counts")
    empty = positive == 0
    small = (positive > 0) & (positive*100 <= area)
    tiny = small & (positive*1000 <= area)
    result = {}
    for label, mask in (("tiny", tiny), ("mid", small & ~tiny), ("small", small),
                        ("large", positive*100 > area)):
        hits = tp[mask]
        union = (tp+fp+fn)[mask]
        miss = (hits == 0).all(1)
        result[label] = dict(n=int(mask.sum()), missed=int(miss.sum()),
                             no_output=int((miss & (fp[mask] == 0).all(1)).sum()),
                             **{"below_"+str(100//d):int((d*hits < union).all(1).sum())
                                for d in (10,4,2)})
    result["empty"] = dict(n=int(empty.sum()), any_response=int((fp[empty] > 0).all(1).sum()),
                           over_or_at_1pct=int((fp[empty]*100 >= area[empty,None]).all(1).sum()))
    return result


def spatial(groups, labels=FOCUS):
    """One observation per class and spatial group with positive labels, not per image."""
    data = list(groups.values())
    require(all(g.keys() == data[0].keys() for g in data), "Spatial groups changed")
    summary = {}
    for label in labels:
        ids = [k for k,v in data[0].items() if label in v and v[label][0]+v[label][2] > 0]
        tp, fp, fn = np.asarray([[g[k][label][:3] for g in data] for k in ids]).transpose(2,0,1)
        truth = tp+fn
        require((truth == truth[:, :1]).all(), "Group support mismatch")
        union = truth+fp
        low = (4*tp < union).all(1)
        summary[label] = dict(positive_groups=len(ids), below_25=int(low.sum()),
                              below_50=int((2*tp < union).all(1).sum()),
                              truth_share_below_25=float(truth[low,0].sum()/truth[:,0].sum()))
    return summary


def report(through):
    folders = cohort(through)
    seen, groups = set(), {}
    truth = None
    for key, path in folders.items():
        parent, name = path.parent, path.name
        require(all((parent/f"{name}.{phase}.done").is_file() for phase in zoom.PHASES),
                "Unfinished group "+key)
        plan = parse(path.with_suffix(".plan.json"))
        require(plan["init"] == zoom.SHA and plan["train"] == DIGESTS["a"], "Wrong training cohort")
        digest = parse(path/"checked.json")["sha256"]
        require(digest not in seen and checksum(path/"final/rs.safetensors") == digest,
                "Duplicate or changed weights")
        seen.add(digest)
        satellite = read_phase(name,"segment",digest,root=parent)["satellite"]
        read_phase(name,"change",digest,root=parent)
        main, groups[key], gold = masks(parse(parent/"scores"/name/"satellite.json"),LABELS["satellite"])
        if truth is None:
            truth = gold
        require(main == satellite and main["groups"] == 79 and truth == gold, "Different validation set")
    counts, positive, area = load_cases(list(folders),folders=folders)
    return dict(n=len(seen), segmentation=spatial(groups), change=persistent(counts,positive,area))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choices = dict(balance=balance,cascade=cascade,query=query)
    parser.add_argument("--through", choices=choices, required=True)
    args = parser.parse_args()
    print(json.dumps(report(choices[args.through]),ensure_ascii=False,indent=2))
