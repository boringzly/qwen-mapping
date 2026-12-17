import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from qwen_rs.backbone import Tuning
from qwen_rs.data import read_inputs
from qwen_rs.diagnostics import edge_counts, scores, small_counts
from qwen_rs.detection import loss
from qwen_rs.model import decode
from qwen_rs.native import focus_loss
from qwen_rs.runtime import build, matches, open_checkpoint, save, warm_start
from scripts.native_experiment import arguments
from scripts.native_report import html, table
from scripts.night import train_args
from scripts.route_language import embed, fit, half_update
from scripts.wording_probe import rephrase


class NativeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_matched_training_flags_and_probes(self):
        for name, value in (("native", 0.), ("focus", .25)):
            for checkpoint in (None, "path/to/checkpoint-500"):
                base = train_args("equal", checkpoint)
                base[base.index("--out")+1] = "runs/native-v1/"+name
                self.assertEqual(arguments(name, checkpoint),
                                 base+["--native-fusion", "--native-lr", ".0005", "--focus-weight", str(value)])
        for task in ("segment", "detect", "change"):
            row = dict(task=task, query="测试", category="private", target="private")
            self.assertNotIn("private", rephrase(row))
            self.assertEqual("测试" in rephrase(row), task != "change")
        rendered = html("# title\n\n"+table(["name", "score"], [["a<b", .25]]))
        self.assertIn("<th>a&lt;b</th><td>25.000%</td>", rendered)

    def test_evaluation_transports_native_and_excludes_wrong_routes(self):
        from qwen_rs.runtime import evaluate

        class Fixed(torch.nn.Module):
            def forward(self, x, prompt, native):
                return dict(task="segment", output=native[:, :1].float()-127)

        gold = torch.tensor([[0., 0.], [1., 1.]])
        item = dict(task="segment", variant="default", prompt="test", size=(2, 2),
                    images=torch.zeros(1, 3, 32, 32), native=(gold*255).byte().expand(1, 3, 2, 2),
                    target=gold[None, None])
        wrong = dict(item, task="detect", target=[[0., 0., 2., 2.]])
        report = evaluate(Fixed(), [item, wrong], torch.device("cpu"), .3, diagnostics=True)
        self.assertEqual(report["spatial_diagnostics"]["segment/default"]["boundary_f1"], 1.)
        self.assertEqual(report["spatial_diagnostics"]["detect/default"]["small_recall"], 0.)
        self.assertEqual(report["metrics"]["detect/default"]["fn"], 1)

    def test_causal_instruction_embeddings_and_isolated_fit(self):
        for kind in ("tiny-dense", "tiny-moe"):
            model = build(kind, Tuning(native_fusion=True), torch.device("cpu")).eval()
            samples = [("change", "两期"), ("detect", "框出小汽车"), ("segment", "提取水体")]
            text = embed(model.backbone, [s for _, s in samples])
            for i, (task, prompt) in enumerate(samples):
                image = torch.randn(2 if task == "change" else 1, 3, 64, 64)
                full = model.backbone(image, prompt)[0][0]
                torch.testing.assert_close(text[i], full, atol=1e-5, rtol=1e-4)
            before = {k: p.detach().clone() for k, p in model.named_parameters()}
            self.assertEqual(fit(model, samples), [1, 1, 1])
            changed = {k for k, p in model.named_parameters() if not torch.equal(p, before[k])}
            self.assertEqual(changed, {"router.1.weight", "router.1.bias"})
            fitted = {k: p.detach().clone() for k, p in model.named_parameters() if k in changed}
            half_update(model, before)
            for k, v in fitted.items():
                torch.testing.assert_close(model.state_dict()[k], (v+before[k])/2)

    def test_original_and_global_inputs_share_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.png"
            data = np.random.default_rng(1).integers(256, size=(71, 97, 3), dtype=np.uint8)
            Image.fromarray(data).save(path)
            views, size = read_inputs([path, path], 64, native=True)
            old, _ = read_inputs([path, path], 64)
            self.assertEqual(size, (97, 71))
            torch.testing.assert_close(views["images"], old["images"])
            np.testing.assert_array_equal(views["native"][1].permute(1, 2, 0).numpy(), data)

    def test_native_checkpoint_odd_shapes_gradients_and_pairing(self):
        cpu = torch.device("cpu")
        for name in ("tiny-dense", "tiny-moe"):
            old = Tuning(multiscale=True)
            new = Tuning(multiscale=True, native_fusion=True)
            settings = dict(model=name, smoke=True, tuning=asdict(old), size=96)
            del settings["tuning"]["native_fusion"]
            current = dict(settings, tuning=asdict(new))
            base, model = build(name, old, cpu).eval(), build(name, new, cpu)
            global_rgb = torch.randn(2, 3, 64, 96)
            rgb = torch.randint(256, (2, 3, 71, 103), dtype=torch.uint8)
            with tempfile.TemporaryDirectory() as tmp:
                save(base, tmp, settings)
                warm_start(model, tmp, current)
                with self.assertRaisesRegex(ValueError, "uint8"):
                    model(global_rgb, "变化", "change")
                for n, task in ((1, "segment"), (2, "change"), (1, "detect")):
                    args = (global_rgb[:n], "查找", task)
                    query = "其他" if n == 1 else None
                    a = base(*args, paired_prompt=query)
                    b = model(*args, paired_prompt=query, native=rgb[:n])
                    if n == 1:
                        self.assertEqual(b["paired"]["output"].shape, b["output"].shape)
                    if task == "detect":
                        torch.testing.assert_close(a["output"], b["output"])
                    else:
                        self.assertEqual(b["output"].shape, (1, 1, 71, 103))
                        torch.testing.assert_close(decode(a, (103, 71)), decode(b, (103, 71)))
                    b["output"].square().mean().backward()
                    readout = model.native_fusion.readout[task]
                    self.assertGreater(readout.weight.grad.abs().sum().item(), 0)
                    torch.nn.init.normal_(readout.weight, std=.05)
                pred = model(global_rgb, "变化", "change", native=rgb)["output"]
                pred.square().mean().backward()
                self.assertGreater(model.native_fusion.stem[1][0].weight.grad.abs().sum().item(), 0)
                save(model, Path(tmp)/"new", current)
                restored, _ = open_checkpoint(Path(tmp)/"new", cpu)
                after = restored(global_rgb, "变化", "change", native=rgb)["output"]
                torch.testing.assert_close(pred, after)
                other = restored(global_rgb, "变化", "change", native=255-rgb)["output"]
                self.assertFalse(torch.allclose(after, other))
                with self.assertRaisesRegex(ValueError, "native_fusion"):
                    warm_start(base, Path(tmp)/"new", settings)

    def test_valid_edges_tolerance_and_ignore(self):
        a = torch.zeros(13, 16, dtype=torch.bool)
        a[:, 6:] = True
        b = torch.zeros_like(a)
        b[:, 8:] = True
        valid = torch.ones_like(a)
        self.assertEqual(scores(edge_counts(a, b, valid))["boundary_f1"], 1.)
        self.assertEqual(scores(edge_counts(a, ~a, valid))["boundary_f1"], 1.)
        self.assertEqual(scores(edge_counts(a, torch.zeros_like(a), valid))["boundary_f1"], 0.)
        self.assertEqual(edge_counts(a, a, a)["gold_edges"], 0)
        valid[:, 6] = False
        self.assertEqual(edge_counts(a, b, valid)["pred_edges"], 0)

    def test_matched_small_boxes_not_rematched_or_double_counted(self):
        gt = [[0., 0., 32., 32.], [40., 40., 80., 80.], [90., 90., 92., 92.]]
        matched = set()
        self.assertEqual(matches([{"xyxy": gt[j]} for j in [1, 0, 0]], gt, matched), 2)
        self.assertEqual(scores(small_counts(gt, matched))["small_recall"], .5)
        z = torch.randn(1, 5, 16, 16)
        initial = loss(z, gt, (128, 128), 1.)
        self.assertGreater(loss(z, gt, (128, 128), 1., focus_weight=.25), initial)
        self.assertEqual(loss(z, gt[1:2], (128, 128), 1., focus_weight=.25),
                         loss(z, gt[1:2], (128, 128), 1.))

    def test_focus_is_valid_and_local(self):
        target = torch.zeros(1, 1, 16, 16)
        logits = torch.zeros_like(target, requires_grad=True)
        self.assertEqual(focus_loss(logits, target, "change"), 0)
        target[:, :, 6, 6] = 1
        target[:, :, 6, 7] = -1
        for task in ("change", "segment"):
            grad, = torch.autograd.grad(focus_loss(logits, target, task), logits)
            self.assertEqual(grad[0, 0, 6, 7], 0)
            self.assertLess(grad[0, 0, 6, 6], 0)
            self.assertEqual(grad[0, 0, 0, 0], 0)
        target[:, :, 9:12] = 1
        self.assertEqual(focus_loss(logits, target, "change"), 0)
