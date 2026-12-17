import unittest
from collections import Counter

import numpy as np

from scripts.land_data import CATEGORIES, KEYS, jobs, remap
from scripts.land_experiment import arguments, check_broad, VALID
from scripts.land_manifest import requests
from scripts.land_scores import collapse, macro_interval
from scripts.land_audit import pair_metrics


class LandTest(unittest.TestCase):
    def test_query_exchange_and_tied_empty_masks(self):
        x = np.array([True, False])
        y = ~x
        empty = np.zeros_like(x)
        self.assertEqual(pair_metrics((x, x), (y, y)), (1., 0.))
        self.assertEqual(pair_metrics((y, x), (x, y)), (0., 1.))
        self.assertEqual(pair_metrics((empty, x), (empty, y)), (0., 0.))

    def test_land_codes_preserve_ignored_and_exclude_other_land(self):
        raw = np.array([0, 1, 2, 3, 6, 7, 10, 12, 13, 14, 17, 18, 19, 20, 21, 23, 24, 25, 30, 255])
        self.assertEqual(remap(raw).tolist(), [0, 1, 1, 8, 8, 2, 2, 2, 2, 4, 4, 5, 6, 0, 10, 0, 7, 3, 0, 255])
        with self.assertRaises(ValueError):
            remap(np.array([31]))

    def test_budget_and_source_matching(self):
        rows = []
        for absent in range(len(KEYS)+1):
            values = [600]*(len(KEYS)+1)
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
            self.assertEqual(Counter(r["query"] for r in rows), {name: 560 for name in CATEGORIES})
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

    def test_shared_group_resampling(self):
        a = {c: {"0": (2, 6), "1": (4, 12)} for c in CATEGORIES}
        b = {c: {"0": (5, 6), "1": (10, 12)} for c in CATEGORIES}
        np.testing.assert_allclose(macro_interval(dict(a=a, b=b), "a", "b"), [50, 50, 50])

    def test_group_metrics(self):
        by = {f"segment/default/{k}@0": dict(n=100, tp=10, fp=8, fn=2, empty=20, empty_pixels=200,
                                             empty_fp=1, routed=100) for k in KEYS}
        total = {k: len(KEYS)*v for k, v in next(iter(by.values())).items()}
        total.update(foreground_iou=.5, empty_false_pixel_rate=.005)
        result = dict(manifest=VALID, weight="hash", variant="broad", side=768, threshold=.3, distinct_prompts=len(KEYS),
                      overlap=[[8, *(10 if c == k else 0 for c in KEYS)] for k in KEYS],
                      metrics={"segment/default": total}, by_source=by, spatial_diagnostics={
                          k: dict(gold_edges=2, pred_edges=2, gold_hit=1, pred_hit=1) for k in by})
        check_broad(result, "hash", "broad")
        report, counts = collapse(result)
        self.assertEqual(report["macro"], .5)
        self.assertEqual(report["classes"]["耕地"]["edge"], .5)
        self.assertEqual(report["classes"]["耕地"]["top"], "其他标注")
        self.assertEqual(report["classes"]["耕地"]["share"], 1)
        result["overlap"][0][1] -= 1
        with self.assertRaises(ValueError):
            check_broad(result, "hash", "broad")
        result["overlap"][0][1] += 1
        self.assertEqual(len(counts), len(KEYS))
        by["segment/default/2@0"]["n"] = 99
        with self.assertRaises(ValueError):
            check_broad(result, "hash", "broad")
