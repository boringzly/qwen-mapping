from types import SimpleNamespace
import unittest

import numpy as np
from rasterio.transform import from_origin

from scripts.scene_data import choose, eligible, replace_pairs, split_scenes
from scripts.scene_index import aligned_mask, lookup, windows
from scripts.scene_experiment import arguments, visual_args


class SceneTests(unittest.TestCase):
    def test_transcription_and_nodata(self):
        # Read the three overlapping screenshots in successive runs of ten IDs.
        expected = [
            0,2,1,2,3,3,3,3,4,6,
            6,5,5,6,6,6,6,7,7,7,
            8,9,10,10,10,10,11,12,13,13,
            13,27,14,14,15,16,17,17,17,17,
            17,17,18,18,18,18,18,18,18,18,
            18,18,18,18,18,18,19,19,20,21,
            21,21,22,21,23,21,21,21,21,21,
            21,21,21,24,25,25,25,25,25,26,
            27,27,28,28,28,28,28,28,28,28,
            28,28,28,28,29,29,29,29,29,29,
            27,27,27,27,27,27,25,25,25,25,
            30,30,30,
        ]
        self.assertEqual(lookup().tolist(), expected)
        image = SimpleNamespace(width=3, height=3, transform=from_origin(10, 10, 1, 1), crs="EPSG:4326")
        label = SimpleNamespace(transform=from_origin(10, 9, 1, 1), crs=image.crs, nodata=0)
        raw = np.array([[0, 2, 31], [110, 65, 64]], dtype=np.uint8)
        result = aligned_mask(raw, label, image)
        np.testing.assert_array_equal(result, [[255]*3, [255, 1, 27], [30, 21, 23]])
        raw[0, 0] = 113
        with self.assertRaises(ValueError):
            aligned_mask(raw, label, image)

    def test_geographic_grouping_and_scene_selection(self):
        rows = [dict(scene=f"R_{i}_0_{i}_0", image=dict(bounds=(2*i, 0, 2*i+1, 1)))
                for i in range(8)]
        rows[1]["image"]["bounds"] = (1, 0, 2, 1)
        rows[3]["scene"] = "R_2_0_77_0"
        splits = split_scenes(rows)
        self.assertEqual(splits[rows[0]["scene"]], splits[rows[1]["scene"]])
        self.assertEqual(splits[rows[2]["scene"]], splits[rows[3]["scene"]])
        self.assertEqual({v[0] for v in splits.values()}, {"train", "val"})
        tile = np.zeros((32, 64), np.uint8)
        tile[:, :16], tile[:, 16:32], tile[:, 32:] = 1, 2, 255
        ws = windows(tile, 32)
        self.assertEqual(len(ws), 1)
        for r in rows:
            r["windows"] = ws
        pool = eligible(rows, splits)["train"]
        pairs = choose(pool, len(pool), 42, True)
        self.assertEqual(len({v["scene"] for v in pairs}), len(pool))
        self.assertTrue(all(sorted(v["categories"]) == [1, 2] for v in pairs))

    def test_substitutions_and_fixed_schedule(self):
        rows = [dict(dataset=3, query=q, instruction="提取"+q, images=["old"]) for q in ("水体", "道路")]
        rows.insert(1, dict(dataset="cd", task="change"))
        fresh = [dict(index=1, group="G", split="train", categories=[15, 30], image="x", mask="y")]
        new = replace_pairs(rows, fresh, {"15": "中覆盖度草地", "30": "冰川/永久积雪"})
        self.assertEqual(new[1], rows[1])
        self.assertEqual(new[0]["instruction"], "提取中覆盖度草地")
        self.assertEqual(new[2]["foreground"], 30)
        self.assertEqual(new[0]["images"], new[2]["images"])
        for arm in ("half", "fresh"):
            ref, actual = visual_args("native"), arguments(arm)
            for field in ("--data", "--out"):
                i = ref.index(field)+1
                ref[i] = actual[i]
            self.assertEqual(actual, ref)
