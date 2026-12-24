from dataclasses import asdict
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from torch.nn import functional as F

from qwen_rs.backbone import Tuning
from qwen_rs.detail import PairAlign, PromptEdge
from qwen_rs.runtime import build, open_checkpoint, save, warm_start
from scripts import detail, zoom
from test_atlas import fixture


class DetailTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_prompt_is_per_instruction(self):
        module = PromptEdge(32)
        x = torch.randn(1, 24, 11, 17).expand(2, -1, -1, -1)
        mask = torch.randn(1, 1, 21, 33).expand(2, -1, -1, -1)
        text = torch.randn(2, 32, requires_grad=True)
        y, edge = module(x, mask, text)
        self.assertTrue(torch.equal(y, mask))
        self.assertFalse(torch.allclose(edge[0], edge[1]))
        with torch.no_grad():
            module.delta.weight.normal_()
        y, edge = module(x, mask, text)
        self.assertFalse(torch.allclose(y[0], y[1]))
        torch.testing.assert_close(y.flip(0), module(x, mask, text.flip(0))[0])
        y.square().mean().backward()
        self.assertGreater(text.grad.abs().sum(), 0)

    def test_alignment_offset_and_temporal_symmetry(self):
        a = F.normalize(torch.randn(1, 12, 10, 10), dim=1)
        b = a.roll(1, 3)
        flow, conf = PairAlign.offsets(torch.cat([a,b]))
        moved = PairAlign.warp(b, flow[:1])
        self.assertGreater(conf[0,0,1:-1,1:-1].mean(), .8)
        self.assertLess((a-moved)[:,:,:,1:-1].abs().mean(), .015)
        self.assertTrue((conf[0,0,:,-1] <= 1).all())
        mod = PairAlign()
        a = torch.randn(1,24,21,33)
        b = a.roll(2,3)
        raw = (a-b).abs()
        self.assertTrue(torch.equal(mod(a,b),raw))
        with torch.no_grad():
            mod.blend.bias.fill_(.4)
        out = mod(a,b)
        torch.testing.assert_close(out, mod(b,a))
        self.assertTrue(torch.all(out >= raw*.5))
        self.assertLess(out.mean(), raw.mean())
        self.assertEqual(mod(a,a).abs().max().item(), 0.)
        out.sum().backward()
        self.assertGreater(mod.descriptor.weight.grad.abs().sum(), 0)

    def test_legacy_warm_start_and_serialization(self):
        device = torch.device("cpu")
        base = Tuning(native_fusion=True, adaptive_fusion=True, multiscale=True)
        tune = Tuning(**dict(asdict(base), **dict.fromkeys(detail.WEIGHTS, True)))
        cfg = dict(model="tiny-dense", smoke=True, tuning=asdict(base))
        with tempfile.TemporaryDirectory() as folder:
            old = build("tiny-dense", base, device).eval()
            save(old, folder, cfg)
            model = build("tiny-dense", tune, device).eval()
            cfg["tuning"] = asdict(tune)
            warm_start(model, folder, cfg)
            save(model, Path(folder)/"new", cfg)
            model, meta = open_checkpoint(Path(folder)/"new", device)
            self.assertTrue(all(meta["tuning"][key] for key in detail.WEIGHTS))
            for task, n in (("segment",1), ("change",2), ("detect",1)):
                kw = dict(images=torch.randn(n,3,64,64), native=torch.randint(
                    256,(n,3,71,83),dtype=torch.uint8), prompt="测试指令",supervise=task)
                with torch.no_grad():
                    self.assertTrue(torch.equal(model(**kw)["output"], old(**kw)["output"]))

    def test_jobs_and_flags(self):
        self.assertCountEqual([n for lane in detail.LANES for n in lane],detail.JOBS)
        for a,b in detail.PAIRS:
            self.assertEqual(detail.ref(a),detail.ref(b))
        for name in detail.JOBS:
            for resume in (None, "checkpoint-250"):
                orig = zoom.args(detail.ref(name), resume)
                orig[orig.index("--out")+1] = str(detail.ROOT/name)
                cmd = detail.args(name,resume)
                self.assertEqual(cmd[:len(orig)], orig)
                for flag in detail.WEIGHTS:
                    self.assertEqual("--"+flag.replace("_","-") in cmd, flag in detail.enabled(name))
        with self.assertRaises(ValueError):
            Tuning(pair_align=True)
        with self.assertRaises(ValueError):
            Tuning(native_fusion=True, edge_decoder=True, prompt_edge=True)

    def test_swift_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            def train(name, *extra):
                cmd = [sys.executable,"mapping.py","train","--smoke","dense","--native-fusion",
                       "--prompt-edge",".05","--pair-align","--hires-decoder","--change-decoder",".08",
                       "--pair-queries","--size","64","--accumulate","1","--save-steps","3",
                       "--epochs","2","--data",tmp,"--out",str(root/name),*extra]
                p = subprocess.run(cmd, env=dict(os.environ,HF_HUB_OFFLINE="1",USE_SWIFT_V5="0"),
                                   capture_output=True,timeout=240)
                self.assertEqual(p.returncode,0,(p.stdout+p.stderr)[-1800:])
                return open_checkpoint(root/name/"final",torch.device("cpu"))
            first, meta = train("first")
            self.assertTrue(all(meta[k]==v for k,v in detail.WEIGHTS.items()))
            second, _ = train("resumed","--resume",str(root/"first/checkpoint-3"))
            for k,v in first.state_dict().items():
                torch.testing.assert_close(v,second.state_dict()[k])
