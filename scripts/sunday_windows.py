"""Additional 2 m RGB crops, restricted to the existing training scenes."""
from scripts.weekend_more import TARGET, stage
from scripts.weekend import ABC, audit, POOL, parse, require, checksum

DATA = POOL.parent/"sunday"
MORE = "08b33bc7550c1d95ad902db9106f34ceb03a49384b69e3f3a9fe5a26d46c2df1"


def main():
    require(checksum(ABC/"sat.json") == audit()["sat"], "Satellite index changed")
    require(checksum(TARGET/"windows.json") == MORE, "Second pass changed")
    old = [t for rows in parse(ABC/"sat.json").values() for t in rows.values()]
    old.extend(parse(TARGET/"windows.json").values())
    for name in ("third", "fourth"):
        target = DATA/name
        path = target/"windows.json"
        if not path.is_file():
            stage(target, old)
        tiles = list(parse(path).values())
        old_xy = {(t["scene"],t["x"],t["y"]) for t in old}
        used = {t[k] for t in old for k in ("sha", "reverse")}
        require(len(tiles) == len({t["sha"] for t in tiles}) == 2100 and
                all(t["split"] == "train" and t["sha"] not in used and
                    (t["scene"],t["x"],t["y"]) not in old_xy for t in tiles), "Window collision")
        print(name, checksum(path), len({t["scene"] for t in tiles}), flush=True)
        old.extend(tiles)


if __name__ == "__main__":
    main()
