import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
from PIL import Image
import rasterio

from qwen_rs.data import Instructions
from scripts.object_data import instruction, select, similar, unit
from scripts.object_experiment import arguments, PARENT, score_check, VALID
from scripts.object_intake import candidates, decode, groups, parent, yolo


class ObjectTest(unittest.TestCase):
    def test_study_differs_only_by_training_sizes(self):
        for resume in (None, "checkpoint-500"):
            a = arguments("fixed", resume)
            b = arguments("mixed", resume)
            b[b.index("--out")+1] = a[a.index("--out")+1]
            self.assertEqual(a+["--train-sizes", "512", "640", "768"], b)
            if not resume:
                self.assertEqual(a[a.index("--init-from")+1], str(PARENT/"final"))
            else:
                self.assertNotIn("--init-from", a)

    def test_reject_incomplete_validation(self):
        with self.assertRaisesRegex(ValueError, "population"):
            score_check(dict(manifest=VALID, sha256="a", global_side=768, alternate=False,
                             threshold=.3, split="val", distinct_prompts=10, smoke=False,
                             by_source={}), "new768", "a")

    def test_groups(self):
        self.assertEqual(parent("风机", "E121.8_N34.4_Level_17"), parent("风机", "E121.8_N34.4_Level_19"))
        self.assertEqual(parent("光伏板", "PV03_1234_5678_0_1"), "PV03_1234_5678")
        self.assertEqual(parent("水产养殖", "GF_001_y1_x2"), "GF_001")
        self.assertEqual(parent("灯杆", "ab_x30_y40"), "ab")
        self.assertEqual(parent("固化池", "GF2022_2m_R_123_456_71_72_255_22"), "R_123_456_71_72")
        self.assertEqual(parent("高压线塔", "sheet_tile_1_22"), "sheet")
        pool = {i: list(range(10+i)) for i in range(10)}
        held = groups(pool)
        self.assertEqual(held, groups(pool))
        self.assertTrue(0 < len(held) < len(pool))
        with self.assertRaises(ValueError):
            candidates({"单要素分割类/彩钢房/images": [["1.tif", ""]]}, Path("."))

    def test_bands_mask_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"novel").mkdir()
            row = dict(name="水产养殖", raw="a.tif", target="gt.tif", split="train", group="sample")
            for label in (False, True):
                with rasterio.open(d/row["target" if label else "raw"], "w", driver="GTiff",
                                   count=1 if label else 4, width=512, height=512, dtype="uint8",
                                   transform=rasterio.transform.from_origin(1000, 1000, 2, 2)) as raster:
                    for k in raster.indexes:
                        plane = np.full((512, 512), k if label else k*32, np.uint8)
                        plane[:20] = 0
                        raster.write(plane, k)
            rec = decode(row, d, d)
            with Image.open(d/rec["image"]) as im:
                self.assertEqual(im.getpixel((25, 25)), (96, 64, 32))
            with Image.open(d/rec["mask"]) as mask:
                self.assertEqual(mask.getpixel((1, 1)), 255)
                self.assertEqual(mask.getpixel((30, 30)), 1)
            invalid = decode(dict(row, target="a.tif"), d, d)
            self.assertEqual(invalid["error"], "mask_shape")

    def test_box_validation_and_queries(self):
        self.assertEqual(yolo("", (512, 512)), {})
        for text in ("2 .5 .5 .2 .2", "0 .2 nan .3 .5", "0 -.1 .2 .3 .4", "1 .5 .3 .3 .5", "0 1 2"):
            with self.assertRaises(ValueError):
                yolo(text, (512, 512))
        b = yolo("0 .5 .5 .25 .25\n1 .97 .5 .1 .5", (512, 512), True)
        self.assertEqual(b["0"][0]["xyxy"], [192, 192, 320, 320])
        self.assertTrue(b["1"][0]["truncated"])
        row = dict(name="灯杆", uid="foo", image="a.jpg", group="a", split="train",
                   boxes=b["0"], second=b["1"], size=[512, 512])
        one, two = (instruction(row, random.Random(2), flag) for flag in (False, True))
        self.assertEqual(one["images"], two["images"])
        self.assertNotEqual(one["boxes"], two["boxes"])
        self.assertTrue("灯杆" in one["instruction"] and "井盖" in two["instruction"])

    def test_screen_and_balance(self):
        rows = [{"positive": i < 75} for i in range(130)]
        self.assertEqual(sum(r["positive"] for r in select(rows, 100)), 70)
        with self.assertRaises(ValueError):
            select(rows, 131)
        im = Image.fromarray(np.random.default_rng(42).integers(0, 256, (32, 32, 3), dtype=np.uint8))
        self.assertEqual(similar([[unit(im)], [-unit(im)]], [unit(im)]).tolist(), [True, False])

    def test_resizing_does_not_change_target_or_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            Image.new("RGB", (128, 64)).save(d/"test.png")
            for split in ("train", "val"):
                row = dict(images=["test.png"], size=[128, 64], split=split, task="detect", group="x",
                           instruction="框出灯杆", id="sample", boxes=[{"xyxy": [2, 3, 6, 10]}])
                (d/f"instructions_{split}.jsonl").write_text(json.dumps(row))
            train = Instructions(d, "train", 128, True)
            valid = Instructions(d, "val", 128, True)
            with self.assertRaises(ValueError):
                valid.train_sizes([64], 42)
            for scales in ([], [44], [32, 32]):
                with self.assertRaises(ValueError):
                    train.train_sizes(scales, 42)
            train.train_sizes([64], 42)
            s = train[0]
            self.assertEqual(s["target"], valid[0]["target"])
            self.assertEqual(s["images"].shape[-2:], (32, 64))
            self.assertEqual(s["native"].shape[-2:], (64, 128))
            self.assertEqual(valid[0]["images"].shape[-2:], (64, 128))
            train.train_sizes([64, 96, 128], 42)
            self.assertEqual(train.global_side(row), train.global_side(dict(row, instruction="换个指令")))


if __name__ == "__main__":
    unittest.main()
