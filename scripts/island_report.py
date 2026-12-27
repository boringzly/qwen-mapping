"""Bind a report to its frozen experiment and distinguish the contrast from the replay count."""
from pathlib import Path

from scripts.ratio_data import checksum, require


FROZEN = "449096a6c90f99a240fd266e94ac63ee2e331054efa5f2af60b8219f83bc4cf4"
MAIN = "scripts/change_islands.py"
REPAIRED = "efc75490cdd8b13789c95c48b4daf673b4ae3cecb7ff2a88f4f81f191961fe5a"


def verify_plan(action, digest, saved, current):
    if saved == current:
        return
    # Only the report writer changed after all eight shards finished. No worker can
    # resume under different sources and no scoring or routing option can change.
    require(action in ("score", "check") and digest == FROZEN, "Changed study")
    expected = {**saved, "code": {**saved["code"], MAIN: REPAIRED}}
    require(current == expected, "Unexpected report revision")


def assemble(digest, saved, scores, code):
    values = dict(scores)
    count = values.pop("matched")
    require(type(count) is int and 0 < count <= saved["n"] and isinstance(saved["matched"], str),
            "Expected a replay count and a comparison label")
    reporter = {MAIN: code[MAIN], "scripts/island_report.py": checksum(Path(__file__))}
    return dict(plan=digest, **saved, **values, match_pairs=count, reporter=reporter)
