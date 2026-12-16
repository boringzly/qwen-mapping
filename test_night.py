import json
import random
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import numpy as np

from qwen_rs.backbone import Tuning
from qwen_rs.model import Interpreter, LocalMatch
from qwen_rs.runtime import build, evaluate, open_checkpoint, save, warm_start
from scripts.ratio_data import matched, stratum
from scripts.night import FLAGS, LANES, arm, consensus, train_args
from scripts.label_audit import describe
from scripts.night_analysis import paired_iou


class NightTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_symmetric_local_match_padding_and_gradients(self):
        match = LocalMatch()
        a, b = torch.randn(2, 1, 64, 3, 5)
        self.assertEqual(match(a, b).count_nonzero().item(), 0)
        torch.nn.init.normal_(match.delta.weight)
        torch.testing.assert_close(match(a, b), match(b, a))
        match(a, b).square().mean().backward()
        self.assertGreater(match.project.weight.grad.abs().sum().item(), 0)
        # A single-pixel map only has its center as a valid match.
        pixel = a[:, :, :1, :1]
        torch.testing.assert_close(match(pixel, pixel), torch.zeros_like(pixel))

    def test_legacy_to_new_modules_and_round_trip(self):
        cpu = torch.device("cpu")
        for name in ("tiny-moe", "tiny-dense"):
            with tempfile.TemporaryDirectory() as tmp:
                old = Tuning(multiscale=True)
                opts = asdict(old)
                for key in ("presence", "local_match", "detail_gate"):
                    del opts[key]
                meta = dict(smoke=True, tuning=opts, size=96, model=name)
                base = build(name, old, cpu).eval()
                save(base, tmp, meta)
                cfg = Tuning(multiscale=True, local_match=True, detail_gate=True, presence=True)
                model = build(name, cfg, cpu).eval()
                current = dict(meta, tuning=asdict(cfg))
                warm_start(model, tmp, current)
                x = torch.randn(2, 3, 64, 96)
                for n, task in [(1, "segment"), (1, "detect"), (2, "change")]:
                    out = model(x[:n], "查找", task)
                    torch.testing.assert_close(out["output"], base(x[:n], "查找", task)["output"])
                    self.assertEqual("presence" in out, n == 2)
                save(model, Path(tmp)/"new", current)
                restored, _ = open_checkpoint(Path(tmp)/"new", cpu)
                torch.testing.assert_close(restored(x, "查找", "change")["presence"], out["presence"])
                with self.assertRaisesRegex(ValueError, "local_match"):
                    warm_start(base, Path(tmp)/"new", meta)
                checkpoint = Path(tmp)/"new"/"rs.json"
                self.assertTrue(json.loads(checkpoint.read_text())["tuning"]["detail_gate"])

    def test_presence_targets_do_not_treat_ignored_pixels_as_change(self):
        for gold, direction in [([0., 0., -1., 0.], 1), ([0., 0., -1., 1.], -1)]:
            logit = torch.zeros(1, requires_grad=True)
            pred = dict(task="change", output=torch.ones(1, 1, 2, 2), route=torch.zeros(1, 3),
                        presence=logit)
            target = torch.tensor(gold).view(1, 1, 2, 2)
            _, loss = Interpreter.losses(pred, target, (2, 2), presence_weight=.2)
            loss.backward()
            self.assertAlmostEqual(logit.grad.item(), .1*direction)

    def test_matched_alternatives_keep_strata_and_replay(self):
        pool = [dict(index=i, name=f"{i}_21{i:05d}.tif", pixels=i % 2, size=[512, 512])
                for i in range(60)]
        pool.extend(dict(index=100+i, name=f"{i}_misc_{i}.tif", pixels=0, size=[1024, 1024])
                    for i in range(100))
        a, b = matched(pool, 6, random.Random(42))
        self.assertEqual(a[:24], b[:24])
        self.assertEqual([stratum(r) for r in a], [stratum(r) for r in b])
        self.assertEqual(sum(r["pixels"] for r in a), 12)
        self.assertEqual(sum(r["pixels"] for r in b), 18)
        self.assertEqual(len({r["index"] for r in a+b}), 36)
        self.assertEqual(matched(pool, 6, random.Random(42)), [a, b])
        with self.assertRaises(ValueError):
            matched(pool, 31, random.Random(42))

    def test_review_scores_disagreements_without_changing_metrics(self):
        class Fixed(torch.nn.Module):
            def forward(self, x, prompt):
                return dict(task="change", output=x)

        item = dict(id="a", source="cd", task="change", variant="default", prompt="找出变化",
                    images=torch.tensor([4., 5., 3., .1]).view(1, 1, 2, 2), size=(2, 2),
                    target=torch.tensor([1., -1., 0., 0.]).view(1, 1, 2, 2))
        args = (Fixed(), [item], torch.device("cpu"), .3)
        report = evaluate(*args, review=True)
        case, = report.pop("review")
        self.assertEqual((case["tp"], case["fp"], case["confident_fp"]), (1, 2, 1))
        self.assertEqual(report, evaluate(*args))

    def test_disagreement_report_requires_consistent_ground_truth(self):
        row = dict(id="a", pixels=1000, positive=0, tp=0, routed=True, confident_fp=1)
        second = dict(row, id="b", positive=5)
        rows = [row, second]
        self.assertEqual([len(group) for group in consensus([rows, rows])], [1, 1])
        other = [dict(row, confident_fp=0), dict(second, tp=1)]
        self.assertEqual(consensus([rows, other]), ([], []))
        with self.assertRaises(ValueError):
            consensus([rows, rows[:1]])
        with self.assertRaises(ValueError):
            consensus([rows, rows[::-1]])

    def test_paired_iou_uses_total_pixels_and_the_same_draws(self):
        tp = np.array([[1, 1, 1], [2, 2, 3]])
        union = np.array([[1, 1, 1], [9, 9, 9]])
        delta, lo, hi = paired_iou(tp, union, 257)
        np.testing.assert_allclose(delta, [0, 0, 10])
        np.testing.assert_array_equal(lo[:2], [0, 0])
        np.testing.assert_array_equal(hi[:2], [0, 0])
        np.testing.assert_allclose(hi[2], 100/9)
        np.testing.assert_allclose(paired_iou(tp, union, 257), (delta, lo, hi))
        with self.assertRaises(ValueError):
            paired_iou(tp, union[:-1])

    def test_audit_counts_pairs_once_and_separates_polarity(self):
        def sample(pair, label):
            return dict(hashes=list(pair), size=[2, 2], label_hash=label, pixels=label.count("1"))
        rows = [sample("ab", "1000"), sample("ba", "1100"), sample("ab", "1100"),
                sample("cd", "0000"), sample("cd", "0100"), sample("ef", "1000"),
                sample("ef", "1000"), dict(error="shape")]
        result = describe(rows, lambda r: np.array(list(r["label_hash"])) == "1")
        self.assertEqual(result["different_masks_rows"], 3)
        self.assertEqual(result["different_masks_groups"], 1)
        self.assertEqual(result["empty_vs_positive_groups"], 1)
        self.assertEqual(result["opposite_order_groups"], 1)
        self.assertEqual(result["min_pair_iou_median"], .5)

    def test_lanes_are_disjoint_with_fixed_budget(self):
        self.assertEqual(set(FLAGS), set(LANES[0]) | set(LANES[1]))
        self.assertFalse(set(LANES[0]) & set(LANES[1]))
        for name in FLAGS:
            args = train_args(name)
            self.assertEqual(args[args.index("--init-from")+1], "runs/full768-v1/final")
            self.assertEqual(args[args.index("--vision-layers")+1], "8" if name == "deep" else "4")
            self.assertEqual(args[args.index("--data")+1], f"/data/cd-ratio-v1/{arm(name)}")
            self.assertNotIn("--init-from", train_args(name, Path("checkpoint-500")))
