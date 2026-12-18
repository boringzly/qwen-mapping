import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from qwen_rs.backbone import Tuning
from qwen_rs.data import Instructions, read_nir
from qwen_rs.model import spectral_distillation
from qwen_rs.runtime import build, warm_start, save, open_checkpoint
from scripts.nir_eval import export_rgb, validate


class SpectralTests(unittest.TestCase):
    def test_rgb_identity_warm_start_and_dual_path(self):
        torch.set_num_threads(2)
        rgb = Tuning(native_fusion=True, adaptive_fusion=True, multiscale=True)
        nir = Tuning(**dict(vars(rgb), spectral=True))
        device = torch.device("cpu")
        a, b = [build("tiny-dense", t, device) for t in (rgb, nir)]
        # Match the learned RGB readout in the starting checkpoint. A newly constructed
        # zero readout cannot propagate a gradient to any local feature on step one.
        torch.nn.init.normal_(a.native_fusion.readout["segment"].weight, std=.1)
        x = torch.randn(1, 3, 64, 64)
        native = torch.randint(1, 255, (1, 3, 63, 49), dtype=torch.uint8)
        channel = torch.randint(1, 255, (1, 1, 63, 49), dtype=torch.uint8)
        def settings(t):
            return dict(model="tiny-dense", tuning=vars(t), smoke=True, size=64)
        args = (x, "提取耕地", "segment", "提取林地", native)
        with tempfile.TemporaryDirectory() as temp:
            save(a, temp, settings(rgb))
            warm_start(b, temp, settings(nir))
            y = a.eval()(*args)["output"]
            with patch.object(b.spectral, "forward", side_effect=AssertionError):
                torch.testing.assert_close(y, b.eval()(*args)["output"])
            torch.testing.assert_close(y, b(*args, nir=channel)["output"])
            with self.assertRaises(ValueError):
                b(*args, nir=native)
            with self.assertRaises(ValueError):
                a(*args, nir=channel)
            pred = b.train()(*args, nir=channel, dual=True)
            fused = pred["fused"]
            (fused["output"].square().mean()+fused["paired"]["output"].square().mean()).backward()
            for layer in (b.spectral.local, b.spectral.grid):
                self.assertTrue(layer.weight.grad.abs().sum() > 0)
            torch.nn.init.normal_(b.spectral.grid.weight, std=.25)
            save(b, temp, dict(settings(nir), nir_mode="distill", nir_index_sha="train", nir_kd_weight=.5))
            net, _ = open_checkpoint(temp, device)
            torch.testing.assert_close(net(*args)["output"], y)
            self.assertFalse(torch.equal(net(*args, nir=channel)["output"], y))
            path = export_rgb(Path(temp), Path(temp)/"rgb-only")
            trimmed, cfg = open_checkpoint(path, device)
            self.assertIsNone(trimmed.spectral)
            self.assertNotIn("nir_index_sha", cfg)
            self.assertEqual(cfg["training_nir_mode"], "distill")
            torch.testing.assert_close(trimmed(*args)["output"], y, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                trimmed(*args, nir=channel)
            with self.assertRaisesRegex(ValueError, "RGB export mismatch"):
                (path/"rs.json").write_text("{}")
                export_rgb(Path(temp), path)

    def test_reject_mixed_modalities_and_mismatched_totals(self):
        protocol = dict(variant="fine", nir_index=None, manifest="val", weight="rgb")
        rows = {str(i): dict(tp=1, fp=0, fn=0, routed=30, n=30) for i in range(26)}
        rows["0"].update(routed=50, n=50)
        metrics = dict(tp=26, fp=0, fn=0, routed=800, n=800)
        r = dict(**protocol, metrics={"segment/default": metrics}, by_source=rows,
                 true_by_predicted={"segment": {"segment": 800}})
        self.assertEqual(len(validate(r, protocol)), 26)
        with self.assertRaisesRegex(ValueError, "protocol"):
            validate(dict(r, nir_index="NIR"), protocol)
        rows["0"]["tp"] = 2
        with self.assertRaisesRegex(ValueError, "totals"):
            validate(r, protocol)

    def test_teacher_gradient_is_stopped_and_ignore_is_respected(self):
        x = torch.tensor([[[[-1., 1., 1., 1., 1.]]]], requires_grad=True)
        t = torch.tensor([[[[2., -2., 2., .2, -3.]]]], requires_grad=True)
        target = torch.tensor([[[[1., 0., -1., 1., 1.]]]])
        loss = spectral_distillation(dict(output=x), dict(output=t), target)
        loss.backward()
        self.assertIsNone(t.grad)
        self.assertLess(x.grad.flatten()[0], 0)
        self.assertGreater(x.grad.flatten()[1], 0)
        self.assertEqual(x.grad.flatten()[2:].abs().sum(), 0)

    def test_whole_image_dropout_and_opt_in(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = np.zeros((32, 32, 3), np.uint8)
            Image.fromarray(image[:, :, 0]).save(root/"nir.png")
            with self.assertRaises(ValueError):
                read_nir(root/"nir.png", (33, 32))
            lines, files = [], {}
            for i in range(6):
                k = f"{i}.png"
                Image.fromarray(image).save(root/k)
                files[k] = dict(image=k, path="nir.png", rgb=hashlib.sha256(image.tobytes()).hexdigest(),
                                sha=hashlib.sha256((root/"nir.png").read_bytes()).hexdigest())
                for j in (1, 2):
                    lines.append(json.dumps(dict(id=f"{i}-{j}", task="segment", images=[k], category=j,
                                                 group="a", split="train", instruction=str(j), size=[32, 32],
                                                 mask="nir.png", foreground=j)))
            (root/"instructions_train.jsonl").write_text("\n".join(lines))
            path = root/"index.json"
            path.write_text(json.dumps(files))
            ds = Instructions(root, "train", 32, True)
            self.assertNotIn("nir", ds[0])
            self.assertEqual(ds.enable_nir(path, dropout=True), 3)
            ds.pair_queries(42)
            self.assertEqual(sum("nir" in ds[i] for i in range(len(ds))), 3)
            files[k]["sha"] = "bad"
            path.write_text(json.dumps(files))
            with self.assertRaises(ValueError):
                ds.enable_nir(path)
