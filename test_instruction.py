"""Offline integration tests. No pretrained weights, network or shared drive needed."""
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from qwen_rs import detection
from qwen_rs.backbone import FAMILIES, Tuning, tiny_config, load_weights
from qwen_rs.data import datasets, read_target, spatial_weights, Instructions
from qwen_rs.model import TASKS, Interpreter, decode, pair_ranking
from qwen_rs.runtime import build, evaluate, open_checkpoint, save, warm_start


CPU = torch.device("cpu")


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(314)

    def test_official_checkpoint_prefixes(self):
        for moe in [False, True]:
            cfg = tiny_config(moe)
            original = FAMILIES[cfg.model_type](cfg)
            with tempfile.TemporaryDirectory() as folder:
                original.save_pretrained(folder)
                loaded = load_weights(folder, cfg, torch.float32)
                torch.testing.assert_close(loaded.state_dict(), original.model.state_dict(), rtol=0, atol=0)

    def test_prompt_affects_every_head_and_router_is_image_independent(self):
        model = build("tiny-dense", Tuning(), CPU).eval()
        for task in TASKS:
            x = torch.randn(2 if task == "change" else 1, 3, 64, 96)
            a = model(x, "选择目标区域", task)
            b = model(x, "只选择其他区域", task)
            other = model(-x, "选择目标区域", task)
            torch.testing.assert_close(a["route"], other["route"])
            self.assertFalse(torch.allclose(a["output"], b["output"]))
            self.assertFalse(torch.allclose(a["output"], other["output"]))
            self.assertEqual(a["output"].shape[1], 5 if task == "detect" else 1)

    def test_language_and_expert_gradients_from_spatial_loss_alone(self):
        for name in ("tiny-dense", "tiny-moe"):
            opt = Tuning(expert_layers=int(name == "tiny-moe"))
            model = build(name, opt, CPU)
            model.backbone.net.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            for task in TASKS:
                model.zero_grad(set_to_none=True)
                inputs = torch.randn(2 if task == "change" else 1, 3, 64, 96)
                y = [[0, 1, 28, 63]] if task == "detect" else torch.rand(1, 1, 64, 96).round()
                pred = model(inputs, "寻找指定地物", task)
                _, loss = model.losses(pred, y, (96, 64))
                loss.backward()
                net = model.backbone.net
                self.assertTrue(torch.isfinite(loss))
                self.assertIsNone(net.visual.blocks[-1].attn.qkv.weight.grad)
                self.assertIsNone(model.router[-1].weight.grad)
                last = net.language_model.layers[-1]
                self.assertGreater(last.self_attn.v_proj.up.weight.grad.norm().item(), 0)
                if name == "tiny-moe":
                    self.assertGreater(last.mlp.experts.down_proj.grad.norm().item(), 0)
                    self.assertIsNone(net.language_model.layers[0].mlp.experts.down_proj.grad)

    def test_unfreeze_vision_and_reject_dense_experts(self):
        with self.assertRaises(ValueError):
            build("tiny-dense", Tuning(expert_layers=1), CPU)
        model = build("tiny-dense", Tuning(vision_layers=1), CPU)
        pred = model(torch.randn(1, 3, 64, 96), "提取水体", "segment")
        pred["output"].square().mean().backward()
        blocks = model.backbone.net.visual.blocks
        self.assertIsNone(blocks[0].attn.qkv.weight.grad)
        self.assertGreater(blocks[-1].attn.qkv.weight.grad.norm().item(), 0)

    def test_paired_multiscale_matches_two_single_queries(self):
        for family in ("tiny-dense", "tiny-moe"):
            model = build(family, Tuning(vision_layers=1, multiscale=True), CPU).eval()
            x = torch.randn(1, 3, 64, 96)
            a, b = "提取水体", "请勾出这张图里全部建筑物的范围"
            calls = []
            visual = model.backbone.net.visual
            hook = visual.register_forward_hook(lambda *_: calls.append(1))
            out = model(x, a, "segment", b)
            hook.remove()
            self.assertEqual(len(calls), 1)
            for prompt, item in ((a, out), (b, out["paired"])):
                ref = model(x, prompt, "segment")
                for key in ("output", "route"):
                    torch.testing.assert_close(item[key], ref[key], atol=1e-5, rtol=1e-4)
            (out["output"].square().mean() + out["paired"]["output"].square().mean()).backward()
            for layer in ("coarse", "middle", "fine"):
                self.assertGreater(getattr(model.pyramid, layer)[0].weight.grad.norm().item(), 0)
            self.assertGreater(visual.blocks[-1].attn.qkv.weight.grad.norm().item(), 0)
            self.assertIsNone(visual.blocks[0].attn.qkv.weight.grad)
            self.assertEqual(model(torch.cat([x, x]), a, "change")["output"].shape[0], 1)

    def test_pair_ranking_ignores_shared_and_missing_pixels(self):
        a = torch.tensor([[[[1., 0., 1., -1.]]]])
        b = torch.tensor([[[[0., 1., 1., 0.]]]])
        x = torch.tensor([[[[2., -2., 5., 5.]]]], requires_grad=True)
        p = dict(task="segment", output=x)
        q = dict(task="segment", output=-x)
        good = pair_ranking(p, q, a, b, (4, 1))
        self.assertLess(good, pair_ranking(p, q, b, a, (4, 1)))
        good.backward()
        self.assertEqual(x.grad[..., 2:].abs().sum().item(), 0.)
        # Coincident centers provide no evidence for either prompt.
        d = dict(task="detect", output=torch.zeros(1, 5, 4, 4))
        boxes = [[0., 0., 2., 2.]]
        self.assertEqual(pair_ranking(d, d, boxes, boxes, (4, 4)), 0.)

    def test_pair_schedule_preserves_queries(self):
        ds = Instructions.__new__(Instructions)
        ds.split = "train"
        ds.items = [(dict(group="scene", images=[str(i//3)], task="segment", category=i%3),
                     "segment", "default", [str(i%3)]) for i in range(12)]
        self.assertEqual(ds.pair_queries(42, 4), 4)
        self.assertEqual(sorted(i for u in ds.units for i in u), list(range(12)))
        for u in ds.units:
            if len(u) == 2:
                self.assertEqual(u[0]//3, u[1]//3)
                self.assertNotEqual(u[0]%3, u[1]%3)
        ds.split = "val"
        with self.assertRaises(ValueError):
            ds.pair_queries(42)

    def test_detect_roundtrip_and_empty_image(self):
        shape, size = (12, 20), (1000, 600)
        boxes = [[0., 0., 130., 190.], [625., 239., 955., 583.]]
        heat, offsets = detection.encode(boxes, size, shape, CPU)
        z = torch.logit(torch.cat([heat[None], offsets]).clamp(1e-6, 1-1e-6))[None]
        out = detection.decode(z, size, threshold=.9)
        self.assertEqual(len(out), 2)
        np.testing.assert_allclose(sorted(r["xyxy"] for r in out), boxes, atol=.002)
        blank = torch.full_like(z, -5., requires_grad=True)
        self.assertEqual(detection.decode(blank, size), [])
        detection.loss(blank, [], size).backward()
        self.assertGreater(blank.grad.norm().item(), 0)

    def test_center_giou_and_confidence(self):
        size = (640, 320)
        boxes = [[155., 42., 169., 55.], [300., 100., 420., 220.]]
        heat, target = detection.encode(boxes, size, (8, 16), CPU)
        pos = heat.eq(1)
        self.assertAlmostEqual(float(detection.center_giou(target, target, pos)), 0, places=5)
        shifted = target.clone()
        shifted[0] += .5
        self.assertGreater(float(detection.center_giou(shifted, target, pos)), 0)
        z = torch.zeros(1, 5, 8, 16, requires_grad=True)
        penalty = detection.loss(z, boxes, size, iou_weight=1., center_weight=2.)
        self.assertGreater(penalty.item(), detection.loss(z, boxes, size).item())
        penalty.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad[0, 1:, pos].abs().sum().item(), 0.)
        self.assertEqual(detection.loss(z, [], size, 1., 2.), detection.loss(z, [], size))

    def test_source_balancing_keeps_every_query(self):
        items = [({"task": t, "dataset": d}, t) for t, d, n in
                 [("segment", 3, 100), ("segment", 35, 4), ("change", 1, 4)]
                 for _ in range(n)]
        weights = spatial_weights(items)
        self.assertAlmostEqual(sum(weights[(t, str(r["dataset"]))] for r, t in items), len(items))
        self.assertAlmostEqual(weights[("segment", "35")] / weights[("segment", "3")], 5.)
        self.assertGreater(weights[("change", "1")], weights[("segment", "35")])

    def test_detector_diagnostics_keep_primary_threshold(self):
        size = (128, 128)
        gold = [[28., 16., 49., 36.]]
        heat, offsets = detection.encode(gold, size, (12, 12), CPU)
        logits = torch.logit(torch.cat([heat[None]*.2, offsets]).clamp(1e-5, 1-1e-5))[None]

        class Fixed(torch.nn.Module):
            def forward(self, *args):
                return dict(task="detect", output=logits)

        row = dict(task="detect", variant="default", source="S", images=torch.zeros(1),
                   size=size, prompt="框出风机", target=gold)
        report = evaluate(Fixed(), [row], CPU, .3, [.15, .25])
        primary = report["metrics"]["detect/default"]
        self.assertEqual(primary["fn"], 1)
        self.assertEqual(primary, report["detector_thresholds"]["0.3"])
        self.assertEqual(primary, report["by_source"]["detect/default/S"])
        self.assertEqual(report["detector_thresholds"]["0.15"]["tp"], 1)

    def test_warm_start_expands_only_visual_tail(self):
        with tempfile.TemporaryDirectory() as path:
            # Save trainable-only tensors as on a CUDA run, with an offline backbone.
            old = Tuning()
            model = build("tiny-dense", old, CPU)
            settings = dict(model="offline", tuning=asdict(old), smoke=False, size=64)
            save(model, path, settings)
            new = Tuning(vision_layers=1)
            expanded = build("tiny-dense", new, CPU)
            visual = expanded.backbone.net.visual.blocks[-1].attn.qkv.weight
            original = visual.detach().clone()
            current = dict(settings, tuning=asdict(new), size=96)
            warm_start(expanded, path, current)
            torch.testing.assert_close(visual, original)
            torch.testing.assert_close(model.router[-1].weight, expanded.router[-1].weight)
            with self.assertRaisesRegex(ValueError, "rank"):
                warm_start(expanded, path, dict(current, tuning=asdict(Tuning(rank=1))))
            with self.assertRaisesRegex(ValueError, "model"):
                warm_start(expanded, path, dict(current, model="other"))

    def test_paired_targets(self):
        boxes = {"boxes": [{"xyxy": [0, 0, 2, 2], "truncated": True},
                           {"xyxy": [1, 1, 3, 3], "truncated": False}]}
        self.assertEqual(len(read_target(None, boxes, "default", (4, 4))), 2)
        self.assertEqual(len(read_target(None, boxes, "intact", (4, 4))), 1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.fromarray(np.eye(4, dtype=np.uint8)).save(root/"m.png")
            row = {"mask": "m.png", "foreground": 1}
            default = read_target(root, row, "default", (4, 4))
            torch.testing.assert_close(1-default, read_target(root, row, "inverse", (4, 4)))

    def test_inference_does_not_require_task_id_and_checks_image_count(self):
        model = build("tiny-dense", Tuning(), CPU).eval()
        with torch.no_grad():
            model.router[-1].weight.zero_()
            model.router[-1].bias.copy_(torch.tensor([0., 10., 0.]))
        x = torch.randn(2, 3, 64, 96)
        with self.assertRaises(ValueError):
            decode(model(x[:1], "前后变化"), (300, 150))
        self.assertEqual(decode(model(x, "前后变化"), (300, 150)).shape, (150, 300))
        with self.assertRaises(ValueError):
            model(x, "<|image_pad|>")

    def test_checkpoint_reload_and_family_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            model = build("tiny-dense", Tuning(), CPU).eval()
            cfg = dict(model="tiny-dense", tuning=asdict(Tuning()), smoke=True)
            save(model, folder, cfg)
            new, _ = open_checkpoint(folder, CPU)
            x = torch.randn(1, 3, 64, 96)
            a, b = model(x, "水体", "segment"), new(x, "水体", "segment")
            self.assertEqual(a["task"], b["task"])
            for field in ("output", "route"):
                torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
            with self.assertRaises(ValueError):
                open_checkpoint(folder, CPU, "tiny-moe")

    def test_multiclass_ignored_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.fromarray(np.array([[0, 1], [2, 255]], dtype=np.uint8)).save(root/"m.png")
            row = dict(mask="m.png", foreground=2, class_ids=[0, 1, 2], ignore_index=255)
            y = read_target(root, row, "default", (2, 2))
            torch.testing.assert_close(y[0, 0], torch.tensor([[0., 0.], [1., -1.]]))
            self.assertEqual(read_target(root, row, "inverse", (2, 2))[0, 0, 1, 1], -1)
            with self.assertRaisesRegex(ValueError, "Unexpected mask"):
                read_target(root, dict(row, class_ids=[0, 2]), "default", (2, 2))
            z = torch.tensor([[[[-1., -1.], [1., 1.]]]], requires_grad=True)
            pred = dict(task="segment", route=torch.zeros(1, 3), output=z)
            loss = Interpreter.losses(pred, y, (2, 2))[1]
            weighted = Interpreter.losses(pred, y, (2, 2), pos_weight=3.)[1]
            torch.testing.assert_close(weighted - loss, 2 * torch.nn.functional.softplus(-z[0, 0, 1, 0]) / 3)
            loss.backward()
            self.assertEqual(z.grad[0, 0, 1, 1], 0)
            self.assertNotEqual(z.grad[0, 0, 1, 0], 0)
            class Fixed(torch.nn.Module):
                def forward(self, *args):
                    return pred
            batch = [dict(task="segment", target=y, images=z, prompt="分割", size=(2, 2), variant="default")]
            result = evaluate(Fixed(), batch, CPU, .3)
            self.assertEqual(result["metrics"]["segment/default"]["foreground_iou"], 1)

    def test_manifest_and_leak_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for s in ("train", "val", "test"):
                records = []
                for task in TASKS:
                    r = dict(task=task, split=s, id=task, group=s, instruction="用户指令",
                             images=[s+"a.png"] + ([s+"b.png"] if task == "change" else []))
                    if task == "detect":
                        r["boxes"] = []
                    records.append(json.dumps(r))
                (root/f"instructions_{s}.jsonl").write_text("\n".join(records), encoding="utf8")
            self.assertEqual([len(d) for d in datasets(root, 64)], [3, 3, 3])
            p = root/"instructions_test.jsonl"
            p.write_text(p.read_text().replace("testa.png", "traina.png"), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Shared source"):
                datasets(root, 64)
            p.unlink()
            train, val, test = datasets(root, 64)
            self.assertEqual((len(train), len(val), test), (3, 3, None))
            (root/"instructions_val.jsonl").unlink()
            with self.assertRaisesRegex(ValueError, "train and val"):
                datasets(root, 64)


if __name__ == "__main__":
    unittest.main()
