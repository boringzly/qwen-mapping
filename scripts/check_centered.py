"""End-to-end parity on predetermined satellite RGB inputs. No annotation pixels are read."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from scripts.centered_land_predict import OUT, ARM, WEIGHTS
from scripts.expert_predict import route
from scripts.map_data import key, training, validation, paint, LABELS
from scripts.night import checksum, parse, require


def check():
    mode = "sam-centered"
    shape = (512, 512)
    for task, query, size, expected in (
            ("detect", "框出道路", shape, "boxes"),
            ("change", "检测水域变化", shape, "unsupported"),
            ("segment", "提取非道路区域", shape, "unsupported"),
            ("segment", "提取道路和水域", shape, "unsupported"),
            ("segment", "提取道路", (256, 512), "unsupported"),
            ("segment", "提取水体", shape, mode)):
        require(route(task, query, size, mode)[0] == expected, "Unexpected expert routing")
    require(route("segment", "提取道路", shape, "sam-land") == ("sam-land", 6), "Previous mode changed")
    require(checksum(OUT / "audit.json") == "405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee"
            and checksum(OUT / "predictions.json") == "5da4e7bc50ea6cefee48f589aafe4ff3708616f182261cd4480b1c304f258a16",
            "Different reference predictions")
    index = parse(OUT / "predictions.json")
    root, rows = validation("land", training("land"))
    for label in (6, 5):
        r = next(r for r in rows if r["foreground"] == label)
        tile = key(r)
        png = OUT / ARM / (tile + ".png")
        require(checksum(png) == index[ARM + tile], "Unverified prediction")
        cmd = [sys.executable, "mapping.py", "predict", "--checkpoint", "runs/transfer-v1/q_land/final",
               "--prompt", "提取" + LABELS[label], "--images", str(root / r["images"][0])]
        with TemporaryDirectory() as tmp:
            base, result = Path(tmp) / "raw", Path(tmp) / "with_expert"
            subprocess.run([*cmd, "--out", str(base)], stdout=subprocess.DEVNULL, check=True)
            subprocess.run([*cmd, "--experts", mode, "--out", str(result)], stdout=subprocess.DEVNULL, check=True)
            info = parse(result / "result.json")
            e = info["experts"]
            require(info["task"] == "segment" and e["label"] == label and e["route"] == mode
                    and e["decoders"] == [ARM] and e["decoder_checkpoint"] == WEIGHTS
                    and checksum(result / e["original"]) == checksum(base / "mask.png"), "Changed original output")
            ref = np.asarray(Image.open(png))
            require(np.array_equal(np.asarray(Image.open(result / e["class_ids"])), ref)
                    and np.array_equal(np.asarray(Image.open(result / e["selected"])), (ref == label) * 255)
                    and np.array_equal(np.asarray(Image.open(result / e["color_map"])), paint(ref)),
                    "Different RGB map, mask or class IDs")
            print("Matched original mask and audited expert output", label, flush=True)


if __name__ == "__main__":
    check()
