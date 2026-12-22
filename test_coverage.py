import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from qwen_rs.mask_training import tile_overlap, extra_loss
from scripts.coverage import args, setup, DATA, ROOT
from scripts.coverage_data import green_box, partition, BATCH
from scripts import coverage_report as report
from scripts.refine_report import markdown


class CoverageTests(unittest.TestCase):
    def test_screen_requires_three_edges(self):
        image = np.zeros((72, 72, 3), dtype=np.uint8)
        boxes = [{"xyxy": [10, 11, 59, 63]}]
        image[11:63, [10, 59], 1] = 220
        self.assertFalse(green_box(image, boxes))
        image[11, 10:59, 1] = 220
        self.assertTrue(green_box(image, boxes))
        image[:, :, 0] = 200  # bright yellow lines are not green
        self.assertFalse(green_box(image, boxes))

    def test_remove_whole_collection_and_preserve_bytes(self):
        rows = [json.dumps(dict(split="train", dataset=d))+"\n" for d in (12, BATCH, "cd", BATCH)]
        keep, removed = partition(rows)
        self.assertEqual(keep, [rows[0], rows[2]])
        self.assertEqual(len(removed), 2)
        with self.assertRaises(ValueError):
            partition([json.dumps(dict(split="val", dataset=BATCH))])

    def test_objective_geometry_and_ignore(self):
        t = torch.zeros(1, 1, 37, 65)
        t[..., :12, :12] = 1
        t[..., -1, -1] = 1
        correct = (t-.5)*22
        shifted = correct.roll(14, -1)
        self.assertLess(tile_overlap(correct,t), .01)
        # The first cell has 144 FP and 144 FN, while the corner has just
        # one FN. The shifted corner pixel is in a 5-row background sliver.
        expected = (144/145 + .4/1.4)/2
        self.assertAlmostEqual(tile_overlap(shifted,t).item(), expected, places=4)
        z = torch.randn_like(t, requires_grad=True)
        t[..., 23:, :] = -1
        tile_overlap(z,t).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(z.grad[..., 23:, :].abs().sum(), 0)
        self.assertLess(z.grad[..., 2, 2], 0)
        self.assertGreater(z.grad[..., 14, 14], 0)
        self.assertEqual(tile_overlap(z,-torch.ones_like(t)), 0)

    def test_sparse_or_empty(self):
        z = torch.full((1,1,32,64), -6.)
        z[..., :32] = 6
        empty = torch.zeros_like(z)
        self.assertGreater(tile_overlap(z,empty), .49)
        empty[..., :32] = -1
        self.assertLess(tile_overlap(z,empty), .002)
        tiny = torch.zeros(1,1,7,9)
        tiny[..., 3, 5] = 1
        self.assertLess(tile_overlap((tiny-.5)*30,tiny), .001)

    def test_tasks_and_pair(self):
        t = torch.ones(1,1,64,64)
        pred = {"output": torch.zeros_like(t)}
        sample = dict(task="change", target=t)
        cfg = {"tile_overlap": .25}
        c = extra_loss(pred,sample,cfg)
        self.assertGreater(c, 0)
        sample.update(task="segment", source="land-cover-v2", paired_target=t)
        both = dict(pred, paired=pred)
        self.assertTrue(torch.allclose(extra_loss(both,sample,cfg), 2*c))
        self.assertEqual(extra_loss(both,sample,{}), 0)
        sample["source"] = "old"
        self.assertEqual(extra_loss(both,sample,cfg), 0)
        self.assertEqual(extra_loss({}, {"task":"detect"},cfg), 0)

    def test_experiment_only_changes_loss(self):
        for prefix, n in (("",2742), ("pilot_",160)):
            a,b = [args(prefix+arm) for arm in ("control","local")]
            for arm,cmd in zip(("control","local"),(a,b)):
                self.assertEqual(setup(prefix+arm)[1], n)
                self.assertEqual(cmd[cmd.index("--data")+1], str(DATA))
                self.assertEqual(cmd[cmd.index("--out")+1], str(ROOT/(prefix+arm)))
                cmd[cmd.index("--out")+1] = "same"
            self.assertEqual(a+["--tile-overlap","0.25"], b)
            self.assertNotIn("--init-from", args(prefix+"local","ckpt"))

    def test_dont_publish_partial_scores(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(report, "ROOT", Path(temp)):
            root = Path(temp)
            (root/"local").mkdir()
            (root/"local/checked.json").write_text('{"sha256":"ok"}')
            (root/"local.state").write_text("train")
            self.assertNotIn("sha256", report.read_arm({}, "local", False))
            (root/"local.train.done").touch()
            (root/"local.legacy.done").touch()  # out of order
            with patch.object(report, "verify", return_value={"sha256":"wrong"}):
                with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
                    report.read_arm({}, "local", False)
            with patch.object(report, "verify", return_value={"sha256":"ok"}), \
                    patch.object(report, "get_phase", return_value={"satellite":{}}) as read:
                cache = {}
                self.assertNotIn("det", report.read_arm(cache, "local", False))
                read.assert_not_called()
                (root/"local.segment.done").touch()
                row = report.read_arm(cache, "local", False)
                read.assert_called_once_with(cache,root,"local","segment","ok")
                self.assertIn("satellite", row)
                self.assertNotIn("cd", row)

    def test_pilot_markdown_never_claims_formal_results(self):
        short = {"pilot_local":dict.fromkeys(report.COLUMNS, 0)}
        page = markdown(dict(short=short, rows={}, done=False), title="Coverage")
        self.assertIn("pilot_local", page)
        self.assertNotIn("正式验证", page)

    def test_historical_cohorts_are_disjoint_and_frozen(self):
        p = np.array([1,10,10,10,0,11])
        a = np.full_like(p,1000)
        counts = np.zeros((len(p),8,3),dtype=int)
        counts[1,:6,1] = 2
        counts[2,0,1] = 3
        counts[3,1,0] = 1   # one historical hit excludes this case
        counts[4,:7,1] = 10
        counts[0,6,0] = 1
        counts[1,7,0] = 1   # exact 10% IoU
        counts[2,7,:2] = [1,1]
        counts[:,:,2] = p[:,None]-counts[:,:,0]
        groups = report.hard_cases(counts,p,a,("control","local"))
        self.assertEqual({k:v["n"] for k,v in groups.items()},
                         dict(silent=1,outside=1,mixed=1,tiny=1,empty=1))
        self.assertEqual(groups["silent"]["control"]["hit"],1)
        self.assertEqual(groups["outside"]["local"]["quality"],1)
        self.assertEqual(groups["mixed"]["local"],dict(hit=1,quality=0))
        self.assertEqual(groups["empty"]["control"]["remaining"],1)
        self.assertEqual(groups["empty"]["local"]["remaining"],0)
