"""Paired per-class boundary and overlap changes, holding validation geography fixed."""
from collections import Counter, defaultdict
import fcntl
import sys

import numpy as np
import torch

from qwen_rs.diagnostics import edge_counts
from scripts import land_registration as study
from scripts.extension_scores import FIELDS, paired_masks
from scripts.land_detail_audit import checked
from scripts.map_data import LABELS, ROOT, SAT_SHA, key, target, training, validation, write
from scripts.night import checksum, parse, require


OUT = ROOT / "registration-classes"
AUDIT = "405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee"
PAIRS = (("same_area", "to_center"), ("same_area", "to_rgb"))


def compare():
    torch.set_num_threads(2)
    study.guard()
    require(not torch.cuda.is_available() and checksum(study.OUT / "audit.json") == AUDIT, "Check source first")
    audit = parse(study.OUT / "audit.json")
    require(audit["val"] == SAT_SHA and set(audit["labels"]) == set(LABELS), "Different validation")
    read, _ = checked(study, study.build, study.STEPS, audit["plan"])
    root, rows = validation("land", training("land"))
    ids = {g: str(i) for i, g in enumerate(sorted({r["group"] for r in rows}))}
    tiles = defaultdict(list)
    for r in rows:
        tiles[key(r)].append(r)
    require(len(ids) == 79 and len(tiles) == 500 and len(rows) == 1000, "Wrong cohort")
    data = {k: defaultdict(lambda: defaultdict(Counter)) for k in study.ARMS}
    for tile, prompts in tiles.items():
        study.guard()
        a, b = prompts
        require(a["mask"] == b["mask"] and a["group"] == b["group"] and
                a["foreground"] != b["foreground"], "Wrong image pairing")
        maps = read(tile)
        gold = torch.from_numpy(target(root, a))
        valid = gold != 255
        for r in prompts:
            c = r["foreground"]
            y = gold == c
            for name, arr in maps.items():
                z = torch.from_numpy(arr) == c
                counts = edge_counts(z, y, valid)
                counts.update(tp=int((z & y).sum()), fp=int((z & ~y & valid).sum()), fn=int((y & ~z).sum()))
                data[name][ids[r["group"]]][LABELS[c]].update(counts)
    cube = {}
    for name, groups in data.items():
        totals = {label: Counter() for label in LABELS[1:]}
        for g in groups.values():
            for label, tally in g.items():
                totals[label].update(tally)
        for label, tally in totals.items():
            ref = audit["rows"][name]["counts"][label]
            require(all(ref[f] == tally[f] for f in FIELDS), "Changed pixel or boundary count")
        cube[name] = {k: {label: [v[f] for f in FIELDS] for label, v in g.items()} for k, g in groups.items()}

    def paired(labels):
        return paired_masks(cube, labels, names=study.ARMS, contrasts=PAIRS)

    for pair, outcome in paired(audit["seven"]).items():
        require(outcome == audit["effects"][pair], "Seven-class replay changed")
    classes = {label: paired([label]) for label in LABELS[1:]}
    for label, effects in classes.items():
        for base, other in PAIRS:
            x, y = (audit["rows"][k]["classes"][label] for k in (base, other))
            delta = effects[other + " − " + base]
            require(np.allclose([delta[f][0] for f in ("macro", "edge")],
                                100*(np.asarray(y)-x), rtol=0, atol=1e-10), "Changed class result")
    return dict(audit=AUDIT, val=SAT_SHA, groups=len(ids), n=len(rows), repeats=2000, seed=42, classes=classes)


if __name__ == "__main__":
    require(__debug__ and sys.argv[1:] in (["score"], ["check"]), "Expected score or check")
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = OUT / "audit.json"
        result = compare()
        if sys.argv[1] == "score" and not dest.exists():
            write(dest, result)
        require(parse(dest) == result, "Changed interval estimates")
        print("Verified", checksum(dest), flush=True)
