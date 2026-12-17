import unittest
from collections import Counter

import numpy as np

from scripts.land_data import CATEGORIES, KEYS, jobs, remap
from scripts.land_experiment import arguments, check_seven, VALID
from scripts.land_manifest import requests
from scripts.land_scores import collapse


class LandTest(unittest.TestCase):
    def test_land_codes_preserve_ignored_and_exclude_other_land(self):
        raw = np.array([0, 1, 2, 3, 6, 7, 10, 12, 13, 14, 17, 18, 19, 20, 21, 23, 24, 25, 30, 255])
        self.assertEqual(remap(raw).tolist(), [0, 1, 1, 0, 0, 2, 2, 2, 2, 4, 4, 5, 6, 0, 0, 0, 7, 3, 0, 255])
        with self.assertRaises(ValueError):
            remap(np.array([31]))

    def test_budget_and_source_matching(self):
        rows = []
        for absent in range(8):
            values = [600]*8
            values[absent] = 0
            for i in range(1100):
                rows.append(dict(scene="A", split="train", x=i, y=absent, counts=values, group="region"))
        batches = jobs(rows, "train")
        groups = [pair for _, count, batch in batches for pair in batch[:count]]
        self.assertEqual(len(groups), 1400)
        for i, pair in enumerate(groups):
            for j, t in enumerate(pair):
                t.update(image=f"{i}-{j}.png", mask="m.png", index=2*i+j)
        small, full = requests(groups, True), requests(groups, False)
        for rows, expected in ((small, 1400), (full, 2800)):
            self.assertEqual(Counter(r["query"] for r in rows), {name: 800 for name in CATEGORIES})
            self.assertEqual(len({r["images"][0] for r in rows}), expected)
            self.assertEqual(len({r["id"] for r in rows}), 5600)
        self.assertEqual([r["instruction"] for r in small], [r["instruction"] for r in full])

    def test_structure_arguments(self):
        args = arguments("diverse")
        for arm, flag in (("align", "--temporal-align"), ("contour", "--contour-refine")):
            b = arguments(arm)
            b[b.index("--out")+1] = args[args.index("--out")+1]
            self.assertEqual([*args, flag], b)
        self.assertNotIn("--train-sizes", args)

    def test_group_metrics(self):
        by = {f"segment/default/{k}@0": dict(n=100, tp=10, fp=8, fn=2, empty=20, empty_pixels=200,
                                             empty_fp=1, routed=100) for k in KEYS}
        total = {k: 7*v for k, v in next(iter(by.values())).items()}
        total.update(foreground_iou=.5, empty_false_pixel_rate=.005)
        result = dict(manifest=VALID, weight="hash", variant="seven", side=768, threshold=.3, distinct_prompts=7,
                      metrics={"segment/default": total}, by_source=by, spatial_diagnostics={
                          k: dict(gold_edges=2, pred_edges=2, gold_hit=1, pred_hit=1) for k in by})
        check_seven(result, "hash", "seven")
        report, counts = collapse(result)
        self.assertEqual(report["macro"], .5)
        self.assertEqual(report["classes"]["耕地"]["edge"], .5)
        self.assertEqual(len(counts), 7)
        by["segment/default/2@0"]["n"] = 99
        with self.assertRaises(ValueError):
            check_seven(result, "hash", "seven")
