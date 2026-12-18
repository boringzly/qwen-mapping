"""Synthetic checks for the 4B weekend comparisons. No model download or private files."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from qwen_rs.data import Instructions
from scripts import weekend, weekend_report
from scripts.weekend_parcel import line_counts, score


class WeekendTest(unittest.TestCase):
    def test_plans_share_rgb_parent_and_resume_own_run(self):
        self.assertEqual(len(weekend.JOBS), 14)
        for name, (variant, seed, flags, _) in weekend.JOBS.items():
            with self.subTest(name=name):
                args = weekend.args(name)
                for option, value in [("--data", weekend.data(name)), ("--out", weekend.ROOT/name),
                                      ("--seed", seed), ("--init-from", weekend.PARENT/"final")]:
                    self.assertEqual(args.count(option), 1)
                    self.assertEqual(args[args.index(option)+1], str(value))
                self.assertEqual(weekend.data(name).name, variant)
                self.assertNotIn("--nir-index", args)
                self.assertEqual("--temporal-align" in args, name in ("combo", "align"))
                if flags:
                    self.assertEqual(args[-len(flags):], flags)
                ck = weekend.ROOT/name/"checkpoint-500"
                resumed = weekend.args(name, ck)
                self.assertNotIn("--init-from", resumed)
                self.assertEqual(resumed[resumed.index("--resume")+1], str(ck))

    def test_second_visit_cannot_pair_with_first(self):
        data = Instructions.__new__(Instructions)
        data.split = "train"
        data.items = [
            (dict(task="segment", category=k, images=["a.png"], group="g", pair_visit=v),
             "segment", "default", [str(k)]) for v in (0, 1) for k in (1, 2)]
        for seed in range(12):
            self.assertEqual(data.pair_queries(seed), 2)
            self.assertEqual({tuple(sorted(u)) for u in data.units}, {(0, 1), (2, 3)})

    def test_line_matching_respects_ignore_and_original_pixel_radius(self):
        target = torch.zeros(7, 7)
        target[0, 0] = -1
        target[3, 3] = 1
        pred = torch.zeros_like(target)
        pred[0, 0] = pred[3, 4] = pred[3, 5] = 1
        self.assertEqual(score(line_counts(pred, target, 0))["f1"], 0.)
        one = score(line_counts(pred, target, 1))
        self.assertEqual(one["precision"], .5)
        self.assertEqual(one["recall"], 1.)
        self.assertEqual(one["length_ratio"], 2.)
        self.assertAlmostEqual(one["f1"], 2/3)
        self.assertEqual(score(line_counts(pred, target, 2))["f1"], 1.)

    @unittest.skipUnless(importlib.util.find_spec("swift"), "Requires the training image")
    def test_hard_background_ignores_void_nearby_and_empty_pairs(self):
        from qwen_rs.swift_trainer import hard_background
        z = torch.zeros(1, 1, 12, 12)
        target = torch.zeros_like(z)
        target[..., 3, 3] = 1
        target[..., 0, 0] = -1
        z[..., 0, 0] = z[..., 5, 5] = z[..., 3, 3] = 8
        z[..., 7, 7] = 4
        z.requires_grad_()
        hard_background(z, target).backward()
        self.assertEqual(z.grad.nonzero().tolist(), [[0, 0, 7, 7]])
        self.assertGreater(z.grad[..., 7, 7].item(), 0.)
        z.grad.zero_()
        loss = hard_background(z, target.clamp_max(0))
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertFalse(z.grad.any())

    def test_queue_progress_does_not_publish_unverified_scores(self):
        with TemporaryDirectory() as d, patch.object(weekend_report, "ROOT", Path(d)):
            base = Path(d)
            (base/"B77.state").write_text("train")
            (base/"B77").mkdir()
            (base/"B77/logging.jsonl").write_text(json.dumps({"global_step/max_steps":"30/2767"})+"\n{")
            (base/"C77.state").write_text("failed-change")
            (base/"lane0.finished").touch()
            status = weekend_report.snapshot({})
            self.assertFalse(status["finished"])
            self.assertEqual(status["rows"]["B77"]["step"], 30)
            self.assertEqual(status["rows"]["wide"]["total"], 5534)
            self.assertNotIn("small", status["rows"]["C77"])
            (base/"lane1.finished").touch()
            status = weekend_report.snapshot({})
            self.assertTrue(status["finished"])
            self.assertFalse(status["done"])
