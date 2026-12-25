import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from qwen_rs.backbone import Tuning
from qwen_rs.cascade import ChangeCascade, ChangeVerifier, RegionDecoder, cascade_loss, verifier_loss
from qwen_rs.runtime import open_checkpoint
from scripts import cascade, zoom
from test_atlas import fixture


class CascadeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_odd_grid_and_suppression(self):
        f = torch.randn(1,24,36,42, requires_grad=True)
        d = torch.randn_like(f).abs()
        x = torch.randn(1,64,5,6)
        s = torch.randn(1,1,9,11)
        mask = torch.randn(1,1,71,83)
        locate, verify = ChangeCascade(), ChangeVerifier()
        candidate, coarse = locate(f,d,x,s,mask)
        self.assertEqual(coarse.shape, (1,1,5,6))
        out, rejection = verify(f,d,coarse,candidate)
        self.assertEqual(rejection.shape, s.shape)
        self.assertTrue(torch.equal(out, mask))
        target = torch.zeros_like(mask)
        target[...,-1,-1] = 1
        coarse.retain_grad()
        rejection.retain_grad()
        verifier_loss(rejection,candidate,target).backward()
        self.assertIsNone(f.grad)
        self.assertGreater(rejection.grad[...,-1,-1].item(), 0)
        self.assertLess(rejection.grad[...,0,0].item(), 0)
        cascade_loss(coarse,candidate,target).backward()
        self.assertLess(coarse.grad[...,-1,-1].item(), 0)
        self.assertGreater(locate.delta.weight.grad.abs().sum(), 0)
        with torch.no_grad():
            verify.reject.bias.fill_(2.)
            suppressed, _ = verify(f,d,coarse,candidate)
            self.assertTrue((suppressed < candidate).all())
            self.assertTrue((candidate - suppressed <= 1.5).all())
            verify.reject.bias.fill_(-2.)
            self.assertTrue(torch.equal(verify(f,d,coarse,candidate)[0], candidate))

    def test_unknown_and_edges(self):
        candidate = torch.zeros(1,1,65,67,requires_grad=True)
        coarse = torch.zeros(1,1,5,5,requires_grad=True)
        reject = torch.zeros(1,1,9,9,requires_grad=True)
        unknown = torch.full_like(candidate,-1)
        loss = cascade_loss(coarse,candidate,unknown)+verifier_loss(reject,candidate,unknown)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        for t in (candidate,coarse,reject):
            self.assertEqual(t.grad.abs().sum().item(),0)
        target = torch.zeros_like(candidate)
        target[...,8,8] = 1
        target[...,40,40] = -1
        verifier_loss(reject,candidate,target).backward()
        self.assertEqual(reject.grad[...,0,0].item(),0)
        self.assertEqual(reject.grad[...,5,5].item(),0)
        self.assertLess(reject.grad[...,-1,-1].item(),0)
        self.assertTrue(torch.isfinite(cascade_loss(coarse,candidate,target)))
        with self.assertRaises(ValueError):
            verifier_loss(reject,candidate,target[...,:30,:30])

    def test_region_identity_and_independent_prompts(self):
        f = torch.randn(2,24,36,42)
        x = torch.randn(2,64,5,6)
        prior = torch.randn(2,1,71,83)
        net = RegionDecoder()
        out, edge = net(f,x,prior)
        self.assertTrue(torch.equal(out,prior))
        self.assertEqual(edge.shape,prior.shape)
        (out.sum()+edge.sum()).backward()
        for head in (net.area,net.border,net.edge):
            self.assertGreater(head.weight.grad.abs().sum(),0)
        with torch.no_grad():
            net.area.weight.normal_(std=.05)
            net.border.weight.normal_(std=.05)
            both = net(f,x,prior)[0]
            for i in (0,1):
                alone = net(f[i:i+1],x[i:i+1],prior[i:i+1])[0]
                torch.testing.assert_close(alone, both[i:i+1], atol=1e-5, rtol=1e-5)
            for v in (0.,1.):
                sim = net.similarities(f, torch.full_like(f[:,:1],v))
                self.assertTrue(torch.isfinite(sim).all())

    def test_design_and_config(self):
        self.assertCountEqual([k for lane in cascade.LANES for k in lane], cascade.JOBS)
        for a,b in cascade.PAIRS:
            self.assertEqual(cascade.ref(a),cascade.ref(b))
        for name in cascade.JOBS:
            for resume in (None, "checkpoint-250"):
                ctrl=zoom.args(cascade.ref(name),resume)
                ctrl[ctrl.index("--out")+1]=str(cascade.ROOT/name)
                cmd=cascade.args(name,resume)
                self.assertEqual(cmd[:len(ctrl)],ctrl)
                for k in cascade.WEIGHTS:
                    self.assertEqual("--"+k.replace("_","-") in cmd,k in cascade.enabled(name))
        for cfg in (dict(change_verifier=True),dict(change_cascade=True),dict(region_decoder=True),
                    dict(native_fusion=True,region_decoder=True,prompt_edge=True),
                    dict(native_fusion=True,change_cascade=True,change_decoder=True,change_proposal=True)):
            with self.assertRaises(ValueError):
                Tuning(**cfg)

    def test_swift_resume_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            def train(name,*extra):
                cmd = [sys.executable,"mapping.py","train","--smoke","dense","--native-fusion",
                       "--pair-queries","--size","64","--accumulate","1","--save-steps","3",
                       "--epochs","2","--data",tmp,"--out",str(root/name),*extra]
                for k,v in cascade.WEIGHTS.items():
                    cmd.extend(["--"+k.replace("_","-"),str(v)])
                p = subprocess.run(cmd,env=dict(os.environ,HF_HUB_OFFLINE="1",USE_SWIFT_V5="0"),
                                   capture_output=True,timeout=240)
                self.assertEqual(p.returncode,0,(p.stdout+p.stderr)[-1700:])
                return open_checkpoint(root/name/"final",torch.device("cpu"))
            first,meta = train("first")
            self.assertTrue(all(meta[k]==v for k,v in cascade.WEIGHTS.items()))
            for layer in (first.change_cascade.delta,first.change_verifier.reject,
                          first.region_decoder.area,first.region_decoder.border):
                self.assertGreater(layer.weight.abs().sum(),0)
            resumed,_ = train("resumed","--resume",str(root/"first/checkpoint-3"))
            for k,v in first.state_dict().items():
                torch.testing.assert_close(v,resumed.state_dict()[k])
