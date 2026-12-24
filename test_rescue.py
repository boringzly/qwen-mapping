import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from qwen_rs.backbone import Tuning
from qwen_rs.proposals import ChangeProposal, hard_negative_loss, local_mask_loss, proposal_loss
from qwen_rs.runtime import open_checkpoint
from scripts import rescue, zoom
from test_atlas import fixture


class RescueTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_native_grid_and_gradient(self):
        model = ChangeProposal()
        self.assertEqual(sum(p.numel() for p in model.parameters()), rescue.PARAMS["change_proposal"])
        f = torch.randn(1,24,36,42, requires_grad=True)
        prior = torch.randn(1,1,71,83)
        support = torch.randn(1,1,9,11)
        out, score = model(f, f.abs(), support, prior)
        self.assertTrue(torch.equal(out, prior))
        self.assertEqual(score.shape, (1,1,5,6))
        target = torch.zeros_like(out)
        target[:,:,-1,-1] = 1
        score.retain_grad()
        (proposal_loss(score,target) + local_mask_loss(out,target)).backward()
        self.assertLess(score.grad[0,0,-1,-1].item(), 0)
        self.assertGreater(model.delta.weight.grad.abs().sum(), 0)
        self.assertGreater(f.grad.abs().sum(), 0)
        with self.assertRaises(ValueError):
            Tuning(change_proposal=True, native_fusion=True)

    def test_no_data_and_hard_mining(self):
        t = torch.zeros(1,1,64,80)
        t[0,0,24,16] = 1
        t[0,0,9,40] = -1
        z = torch.zeros_like(t)
        z[0,0,24,15] = 10  # near a positive in a neighbouring tile
        z[0,0,10,40] = 9   # unknown window
        z[0,0,51,63] = 4   # true hard training negative
        z.requires_grad_()
        hard_negative_loss(z,t).backward()
        self.assertEqual(z.grad.nonzero().tolist(), [[0,0,51,63]])
        self.assertGreater(z.grad.max(), 0)
        score = torch.zeros(1,1,4,5, requires_grad=True)
        proposal_loss(score,t).backward()
        self.assertEqual(score.grad[0,0,0,2].item(), 0)
        for fill in (1., -1.):
            t.fill_(fill)
            self.assertEqual(hard_negative_loss(z,t).item(), 0.)
        self.assertEqual(local_mask_loss(z,t).item(), 0.)
        self.assertEqual(proposal_loss(score,t).item(), 0.)
        t.zero_()
        self.assertGreater(hard_negative_loss(z,t).item(), 0.)
        self.assertEqual(local_mask_loss(z,t).item(), 0.)

    def test_missed_corner_gets_supervision(self):
        z = torch.full((1,1,67,85), -20., requires_grad=True)
        t = torch.zeros_like(z)
        t[...,-1,-1] = 1
        t[...,-1,-2] = -1
        local_mask_loss(z,t).backward()
        self.assertLess(z.grad[0,0,-1,-1], -.1)
        self.assertEqual(z.grad[0,0,-1,-2], 0)
        self.assertEqual(z.grad[0,0,0,0], 0)

    def test_matched_design(self):
        self.assertCountEqual([n for lane in rescue.LANES for n in lane],rescue.JOBS)
        self.assertEqual({(0,0,0)} | {v for k,v in rescue.JOBS.items() if not k.endswith("77")},
                         set(itertools.product((0,1), repeat=3)))
        for a,b in rescue.PAIRS:
            self.assertEqual(rescue.ref(a),rescue.ref(b))
        for name in rescue.JOBS:
            for resume in (None,"checkpoint-250"):
                orig = zoom.args(rescue.ref(name), resume)
                orig[orig.index("--out")+1] = str(rescue.ROOT/name)
                cmd = rescue.args(name,resume)
                self.assertEqual(cmd[:len(orig)], orig)
                for key in rescue.WEIGHTS:
                    self.assertEqual("--"+key.replace("_","-") in cmd,key in rescue.enabled(name))

    def test_no_false_positive_tradeoff(self):
        stats = {k:dict(zip(rescue.LIMITS,rescue.BASELINE)) for k in ("tiles","rescue","tiles77","rescue77")}
        rows = {k:dict(small_miss=n) for k,n in zip(stats,(875,874,944,920))}
        check = lambda: rescue.checks(rows,stats)
        self.assertTrue(check()["rescue"]["passed"])
        self.assertFalse(check()["rescue77"]["passed"])
        for k in rescue.LIMITS:
            stats["rescue"][k] += 1
            self.assertFalse(check()["rescue"]["passed"])
            stats["rescue"][k] -= 1
        rows["rescue"]["small_miss"] = 875
        self.assertFalse(check()["rescue"]["passed"])

    def test_swift_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            def train(name,*extra):
                cmd = [sys.executable,"mapping.py","train","--smoke","dense","--native-fusion",
                       "--pair-queries","--size","64","--accumulate","1","--save-steps","3",
                       "--epochs","2","--data",tmp,"--out",str(root/name),*extra]
                for key,value in rescue.WEIGHTS.items():
                    cmd.extend(["--"+key.replace("_","-"),str(value)])
                p = subprocess.run(cmd, env=dict(os.environ,HF_HUB_OFFLINE="1",USE_SWIFT_V5="0"),
                                   capture_output=True,timeout=240)
                self.assertEqual(p.returncode,0,(p.stdout+p.stderr)[-1800:])
                return open_checkpoint(root/name/"final",torch.device("cpu"))
            first, meta = train("first")
            self.assertTrue(all(meta[k]==v for k,v in rescue.WEIGHTS.items()))
            self.assertFalse(set(meta["tuning"]) & {"local_mask","hard_negative"})
            self.assertGreater(first.change_proposal.delta.weight.abs().sum(), 0)
            second, _ = train("resumed","--resume",str(root/"first/checkpoint-3"))
            for k,v in first.state_dict().items():
                torch.testing.assert_close(v,second.state_dict()[k])
