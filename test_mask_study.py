from dataclasses import asdict
import tempfile
import unittest

import torch
from torch.nn import functional as F

from qwen_rs.backbone import Tuning
from qwen_rs.native import ContourRefine, TemporalAlign, contour_loss
from qwen_rs.runtime import build, open_checkpoint, save, warm_start
from scripts.mask_stress import check_routes, move, ordered_labels, selection, transform
from scripts.object_experiment import MASK_ARMS, arguments


class MaskTest(unittest.TestCase):
    def test_count_misroutes_instead_of_dropping_foregrounds(self):
        row = dict(n=568, routed=531, empty=0, tp=40, fp=10, fn=100)
        data = dict(metrics={"segment/default": row},
                    by_source={"segment/default/broad": row, "change/default/empty": dict(n=128, routed=128)},
                    true_by_predicted={"segment": {"segment": 531, "detect": 37, "change": 0}},
                    route_errors=[dict(prompt="A", expected="segment", predicted="detect")],
                    segment_prompts={"A": 37, "B": 531})
        check_routes(data)
        data["route_errors"] = []
        with self.assertRaises(ValueError):
            check_routes(data)
        data["by_source"]["change/default/empty"]["routed"] = 127
        with self.assertRaisesRegex(ValueError, "change routing"):
            check_routes(data)

    def test_shift_native_global_and_no_wrap(self):
        native = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
        native[0, :, 12:16, 10:14] = 255
        native[0, :, :, -1] = 30
        item = dict(native=native, images=native.float()/127.5-1, target=torch.ones(1, 1, 32, 32))
        out = transform(item, "identical-shift", (4, 0), True)
        self.assertTrue((out["native"][1, :, 12:16, 14:18] == 255).all())
        self.assertTrue((out["native"][1, :, :, :4] == 0).all())
        self.assertTrue((out["target"] == 0).sum() == 16**2)
        self.assertTrue((item["target"] == 1).all())
        torch.testing.assert_close(out["images"], out["native"].float()/127.5-1)
        self.assertTrue((move(native[0], 0, -4)[:, 8:12, 10:14] == 255).all())

    def test_equal_control_and_blind_stress_selection(self):
        for name, flag in MASK_ARMS.items():
            args = arguments(name)
            ref = arguments("fixed")
            args[args.index("--out")+1] = ref[ref.index("--out")+1]
            self.assertEqual(args, [*ref, flag])
        rows = [dict(id=str(i), pixels=100, positive=i%3) for i in range(420)]
        self.assertEqual(ordered_labels([(r,) for r in rows], sorted(rows, key=lambda r: r["id"])), rows)
        with self.assertRaises(ValueError):
            ordered_labels([(r,) for r in rows], [*rows[1:], rows[-1]])
        sample = selection(rows)
        self.assertEqual(len(sample), 320)
        self.assertEqual(sample, selection([dict(r, tp=0, fp=100) for r in rows]))

    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(903)

    def test_masked_contours(self):
        with self.assertRaises(ValueError):
            Tuning(contour_refine=True)
        z = torch.zeros(1, 1, 33, 45, requires_grad=True)
        target = torch.zeros_like(z)
        target[..., 8:25, 15:30] = 1
        target[..., :7, :] = -1
        loss = contour_loss(z, target)
        loss.backward()
        self.assertEqual(z.grad[..., :7, :].abs().sum(), 0)
        self.assertLess(z.grad[0, 0, 8, 17], 0)
        self.assertGreater(z.grad[0, 0, 13, 17], 0)
        self.assertEqual(contour_loss(z, torch.full_like(z, -1)), 0)
        module = ContourRefine()
        initial, edge = module(torch.randn(1, 24, 17, 23), z)
        torch.testing.assert_close(initial, z)
        self.assertEqual(edge.shape, z.shape)

    def test_matching_has_no_padding_or_time_direction_bias(self):
        with self.assertRaises(ValueError):
            Tuning(temporal_align=True)
        a = F.normalize(torch.randn(1, 8, 10, 12), dim=1)
        b = torch.roll(a, 1, dims=3)
        aligned, _ = TemporalAlign.match(torch.cat((a, b)))
        self.assertLess(aligned[..., 1:-1].mean(), (a-b).abs()[..., 1:-1].mean()*.4)
        ones = torch.ones(2, 8, 1, 1)
        diff, center = TemporalAlign.match(ones)
        self.assertTrue(center.eq(1).all() and diff.eq(0).all())
        module = TemporalAlign()
        x, y = torch.randn(1, 24, 13, 17), torch.randn(1, 24, 13, 17)
        self.assertTrue(module(x, y).eq(0).all())
        torch.nn.init.normal_(module.delta.weight)
        torch.testing.assert_close(module(x, y), module(y, x))

    def test_legacy_to_paired_segmentation_and_change(self):
        old = Tuning(native_fusion=True, multiscale=True, adaptive_fusion=True, small_head=True)
        new = Tuning(**dict(asdict(old), contour_refine=True, temporal_align=True))
        device = torch.device("cpu")
        model = build("tiny-dense", new, device)
        base = build("tiny-dense", old, device).eval()
        torch.nn.init.normal_(base.native_fusion.readout["change"].weight, std=.1)
        old_settings = asdict(old)
        for k in ("contour_refine", "temporal_align"):
            old_settings.pop(k)
        cfg = dict(model="tiny-dense", size=64, smoke=True, tuning=old_settings)
        config = dict(cfg, tuning=asdict(new))
        with tempfile.TemporaryDirectory() as tmp:
            save(base, tmp, cfg)
            warm_start(model, tmp, config)
            x = torch.randn(2, 3, 64, 64)
            native = torch.randint(256, (2, 3, 65, 73), dtype=torch.uint8)
            target = torch.zeros(1, 1, 65, 73)
            target[..., 5:19, 7:26] = 1
            for task, n in (("segment", 1), ("change", 2)):
                args = (x[:n], "提取", task, "树冠" if n == 1 else None, native[:n])
                pred = model(*args)
                torch.testing.assert_close(pred["output"], base(*args)["output"])
                loss = model.losses(pred, target, (73, 65))[1]
                if task == "segment":
                    self.assertIn("contour", pred["paired"])
                    loss += model.losses(pred["paired"], 1-target, (73, 65))[1]
                else:
                    self.assertNotIn("contour", pred)
                loss.backward()
            for layer in (model.contour_refine.delta, model.contour_refine.edge, model.temporal_align.delta):
                self.assertGreater(layer.weight.grad.abs().sum(), 0)
            save(model, tmp, config)
            reloaded, _ = open_checkpoint(tmp, device)
            torch.testing.assert_close(reloaded(*args)["output"], pred["output"])
            with self.assertRaises(ValueError):
                warm_start(base, tmp, cfg)
