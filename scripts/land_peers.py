"""Can the other training tiles in a spatial group predict the shift of a withheld tile?"""
from collections import defaultdict
import fcntl
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

from scripts import land_registration as reg
from scripts.map_data import DATA, DIGEST, LABELS, ROOT, key, rgb, target, training, write
from scripts.night import checksum, parse, require
from scripts.offset_holdout import contrast, offsets


OUT = ROOT / "land-peers"
MIN_SUPPORT = 3
RADIUS = 2
SEED = 1257


def estimate(others):
    """Return the group center and agreement flag, with no own vote."""
    if len(others) < MIN_SUPPORT:
        return None
    center = np.rint(np.median(others, axis=0)).astype(int)
    distances = np.abs(np.asarray(others) - center).max(1)
    return dict(offset=center.tolist(), tight=bool(np.median(distances) <= RADIUS), votes=len(others))


def predict(rows, index):
    groups = defaultdict(dict)
    for row in rows:
        require(row["split"] == "train" and row["dataset"] == "land-cover-v2", "Training tiles only")
        k = key(row)
        hits = groups[row["group"]]
        if index[k]["accepted"]:
            hits[k] = index[k]["offset"]
    anchors = offsets({g:list(hits.values()) for g, hits in groups.items()})
    peers = {}
    for row in rows:
        k, group = key(row), row["group"]
        # Deliberately exclude the evaluated tile even if it passed the first-stage screen.
        proposal = estimate([d for t,d in groups[group].items() if t != k])
        if proposal is not None:
            peers[k] = dict(proposal, anchor=list(map(int, anchors[group])))
    return peers


def setup():
    reg.guard()
    require(not (OUT/"stop").exists(), "Paused")
    cfg = reg.plan()
    rows = training("land")
    index = parse(reg.scan.OUT/"private-index.json")
    require(len(rows) == len(index) == 9100 and set(map(key, rows)) == set(index)
            and len({r["group"] for r in rows}) == 414, "Training keys changed")
    peers = predict(rows, index)
    require(all(v["anchor"] == cfg["center"] for v in peers.values()), "Anchor changed")
    return rows, index, peers


def worker(job):
    row, proposal = job
    require(row["split"] == "train" and not (OUT/"stop").exists(), "Invalid split or paused")
    image, y = rgb(DATA,row)[0], target(DATA,row)
    global_counts = contrast(image, y, proposal["anchor"])
    peer_counts = contrast(image, y, proposal["offset"])
    require(np.array_equal(global_counts[:,:2],peer_counts[:,:2]), "Different boundary support")
    return np.column_stack((global_counts[:,:3],peer_counts[:,2]))


def summary(totals, counts):
    # Each undirected boundary appears once on each side. Pair within a group before resampling.
    per_group = np.stack([totals[g] for g in sorted(totals)])
    sides = per_group.sum(1)
    require(not (sides % 2).any(), "Invalid boundary counts")
    sides //= 2
    use = sides[:,0] > 0
    delta = (sides[use,3] - sides[use,2]) / sides[use,0]
    require(len(delta) > 0, "No comparisons")
    trials = np.random.default_rng(SEED).choice(delta, (2000,len(delta))).mean(1)
    return dict(n=counts["n"], moved=counts["moved"], groups=len(totals), informative=int(use.sum()),
                gain=float(delta.mean()), interval=np.percentile(trials,[2.5,97.5]).tolist(),
                better=int((delta>0).sum()), worse=int((delta<0).sum()), edges=sides.sum(0).tolist(),
                classes=dict(zip(LABELS,per_group.sum(0).tolist())))


def study():
    rows, index, peers = setup()
    jobs = [(r,peers[key(r)]) for r in rows if key(r) in peers]
    total = defaultdict(lambda: defaultdict(lambda: np.zeros((11,4),np.int64)))
    counts = defaultdict(lambda: defaultdict(int))
    with Pool(8) as pool:
        for i, ((row,p), result) in enumerate(zip(jobs, pool.imap(worker,jobs,chunksize=12),strict=True), 1):
            entry = index[key(row)]
            band = "accepted" if entry["accepted"] else "weak" if entry["eligible"] else "sparse"
            tags = [band, band + ("_tight" if p["tight"] else "_loose")]
            for tag in tags:
                total[tag][row["group"]] += result
                counts[tag]["n"] += 1
                counts[tag]["moved"] += int(p["anchor"] != p["offset"])
            if i % 2000 == 0 or i == len(jobs):
                print("Checked", i, len(jobs), flush=True)
    result = {k:summary(v,counts[k]) for k,v in sorted(total.items())}
    bands = ("accepted","weak","sparse")
    require(sum(result[t]["n"] for t in bands) == len(peers)
            and all(result[t]["n"] == result[t+"_tight"]["n"] + result[t+"_loose"]["n"]
                    for t in bands), "Missing groups")
    code = {p:checksum(Path(p)) for p in ("scripts/land_peers.py","scripts/offset_holdout.py",
                                          "scripts/land_registration.py","scripts/land_offsets.py")}
    return dict(train=DIGEST, source=reg.OFFSET_AUDIT, index=reg.OFFSET_INDEX, n=len(rows), groups=414,
                min_support=MIN_SUPPORT, radius=RADIUS, seed=SEED, with_peers=len(peers), code=code,
                columns=["total","original","global","peers"], strata=result)


def main(task):
    require(__debug__ and task in ("run","check"), "Expected run or check")
    OUT.mkdir(exist_ok=True)
    with (OUT/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = OUT/"audit.json"
        if task == "run":
            require(not dest.exists(), "Existing study")
            write(dest, study())
        else:
            require(parse(dest) == study(), "Different replay")
            write(OUT/"checked.json", dict(audit=checksum(dest),train=DIGEST))
        print(task, checksum(dest), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
