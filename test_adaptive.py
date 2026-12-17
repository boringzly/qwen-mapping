import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from qwen_rs.backbone import Tuning
from qwen_rs.model import decode
from qwen_rs.native import AdaptiveFusion
from qwen_rs.runtime import build, open_checkpoint, save, warm_start


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(71)

    def test_dynamic_filter_is_neutral_then_prompt_and_location_specific(self):
        with self.assertRaises(ValueError):
            Tuning(small_head=True)
        gate = AdaptiveFusion(12)
        args = (torch.randn(1, 24, 9, 13).expand(2, -1, -1, -1), torch.randn(2, 12),
                torch.zeros(2, 1, 8, 8), "segment")
        weights = gate(*args)
        self.assertTrue(weights.eq(1).all())
        weights[0].mean().backward()
        opt = torch.optim.SGD(gate.parameters(), lr=.2)
        opt.step()
        weights = gate(*args)
        self.assertTrue(((weights > 0) & (weights < 2)).all())
        self.assertFalse(torch.allclose(*weights.unbind()))
        self.assertGreater(weights[0].std().item(), 0)

    def test_shared_nms_and_pixel_cutoff(self):
        def raw(cell, score, side=16):
            z = torch.full((1, 5, 4, 4), -20.)
            z[0, :, 1, cell] = torch.tensor([score, 0., 0., *([torch.logit(torch.tensor(side/128))]*2)])
            return z
        pred = dict(task="detect", output=raw(1, 2.), small=raw(1, 4.))
        kept = decode(pred, (128, 128))
        self.assertEqual(len(kept), 1)
        self.assertGreater(kept[0]["score"], .97)
        for side, count in ((32, 2), (34, 1)):
            pred["small"] = raw(2, 1., side)
            self.assertEqual(len(decode(pred, (128, 128))), count)
        self.assertEqual(decode(pred, (128, 128), .99), [])

    def test_prior_checkpoint_paired_gradients_and_roundtrip(self):
        cpu = torch.device("cpu")
        for name in ("tiny-dense", "tiny-moe"):
            old, new = Tuning(native_fusion=True), Tuning(native_fusion=True, adaptive_fusion=True, small_head=True)
            base, model = build(name, old, cpu).eval(), build(name, new, cpu)
            cfg = dict(model=name, smoke=True, tuning=asdict(old), size=64)
            for key in ("adaptive_fusion", "small_head"):
                del cfg["tuning"][key]
            with tempfile.TemporaryDirectory() as tmp:
                for readout in base.native_fusion.readout.values():
                    torch.nn.init.normal_(readout.weight, std=.05)
                save(base, tmp, cfg)
                current = dict(cfg, tuning=asdict(new))
                warm_start(model, tmp, current)
                image = torch.randn(2, 3, 64, 64)
                rgb = torch.randint(256, (2, 3, 67, 95), dtype=torch.uint8)
                for task, n in (("segment", 1), ("change", 2), ("detect", 1)):
                    args = (image[:n], "风机", task, "小汽车" if n == 1 else None, rgb[:n])
                    pred = model(*args)
                    torch.testing.assert_close(pred["output"], base(*args)["output"])
                    self.assertEqual("small" in pred, task == "detect")
                    if task == "detect":
                        for item, boxes in ((pred, [[25., 20., 42., 35.]]), (pred["paired"], [])):
                            self.assertEqual(item["small"].shape, (1, 5, 34, 48))
                            loss = model.losses(item, boxes, (95, 67), iou_weight=1.)[1]
                            self.assertTrue(torch.isfinite(loss))
                            loss.backward(retain_graph=True)
                        self.assertGreater(model.small_head.refine[-1].weight.grad.abs().sum().item(), 0.)
                self.assertGreater(model.adaptive_fusion.instruction[-1].weight.grad.abs().sum().item(), 0.)
                save(model, Path(tmp)/"new", current)
                other, _ = open_checkpoint(Path(tmp)/"new", cpu)
                torch.testing.assert_close(other(*args)["small"], pred["small"])
                with self.assertRaisesRegex(ValueError, "adaptive_fusion"):
                    warm_start(base, Path(tmp)/"new", cfg)
