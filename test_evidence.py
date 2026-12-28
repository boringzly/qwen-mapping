"""CPU coverage in the project image. No samples, model downloads or GPUs required."""
from dataclasses import asdict
import tempfile
import unittest

import torch

from qwen_rs.backbone import Tuning
from qwen_rs.evidence import EvidenceDecoder, displacement, prototypes, pyramid
from qwen_rs.runtime import build, open_checkpoint, params, restore, save, warm_start


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(712)

    def test_flags(self):
        for kw in (dict(evidence_decoder=1),dict(evidence_decoder=3,query_decoder=True,native_fusion=True),
                   dict(evidence_decoder=2,query_decoder=True,native_fusion=True,spectral=True)):
            with self.assertRaises(ValueError):
                Tuning(**kw)

    def test_local_correspondence(self):
        f = torch.eye(36).view(36,6,6)
        z = torch.stack([f,torch.roll(f,1,-1)])
        shift = displacement(z,True)
        center = displacement(z,False)
        self.assertEqual(shift.shape,(1,10,6,6))
        torch.testing.assert_close(shift,displacement(z.flip(0),True))
        self.assertEqual(float(center.max()),0.)
        self.assertEqual(float(shift[0,9,3,3]),1.)
        self.assertEqual(float(shift[0,9,3,0]),.5)
        self.assertEqual(float(shift[0,4].max()),0.)

    def test_scene_memory(self):
        x = torch.tensor([[[[2.,4.,6.]]]])
        p = torch.tensor([[[[1.,1.,0.]],[[0.,0.,1.]],[[0.,0.,0.]]]])
        torch.testing.assert_close(prototypes(x,p),torch.tensor([[[[2.,2.,3.]]]]))

    def test_native_features(self):
        dec = EvidenceDecoder(32,2).train()
        self.assertFalse(dec.frozen.training)
        a = torch.randint(256,(2,3,64,80),dtype=torch.uint8)
        for k,m in dec.frozen.items():
            frames = a[:1] if k=="land" else a
            fine,mid,scores,_ = pyramid(m,frames)
            expected = m(frames.unsqueeze(0))
            torch.testing.assert_close(scores,torch.nn.functional.avg_pool2d(expected,2),rtol=1e-4,atol=1e-5)
            self.assertEqual(fine.shape,(1,32,32,40))
            self.assertEqual(mid.shape,(1,64,16,20))
        x,y = dec.observe(a,"change")
        u,v = dec.observe(a.flip(0),"change")
        torch.testing.assert_close(x,u)
        torch.testing.assert_close(y,v,rtol=1e-4,atol=1e-5)
        self.assertFalse(y.requires_grad)
        dec.mode = 1
        self.assertFalse(torch.equal(y,dec.observe(a,"change")[1]))

    def test_warm_start_save_and_gradient(self):
        device = torch.device("cpu")
        for num,kind in ((1,"tiny-dense"),(2,"tiny-moe")):
            with tempfile.TemporaryDirectory() as tmp:
                base = Tuning(native_fusion=True,query_decoder=True,semantic_bridge=True,change_decoder=True)
                old = build(kind,base,device).eval()
                save(old,tmp,dict(tuning=asdict(base),model=kind,smoke=True))
                tune = Tuning(**dict(asdict(base),evidence_decoder=num))
                settings = dict(tuning=asdict(tune),model=kind,smoke=True)
                net = build(kind,tune,device)
                warm_start(net,tmp,settings)
                self.assertTrue(any(k.endswith("running_var") for k in params(net,False)))
                images = torch.randn(2,3,64,64)
                rgb = torch.randint(256,(2,3,63,69),dtype=torch.uint8)
                for task in ("segment","change","detect"):
                    n = 2 if task=="change" else 1
                    args = dict(images=images[:n],prompt="水域",native=rgb[:n],supervise=task,
                                paired_prompt="林地" if task=="segment" else None)
                    with torch.no_grad():
                        net.eval()
                        before = net(**args)
                        torch.testing.assert_close(before["output"],old(**args)["output"])
                    if task=="detect":
                        continue
                    net.train()
                    net.zero_grad(set_to_none=True)
                    result = net(**args)
                    out = result["output"]
                    self.assertEqual(tuple(out.shape),(1,1,63,69))
                    loss = out.mean()
                    if task=="segment":
                        loss = loss + result["paired"]["output"].mean()
                    loss.backward()
                    dec = net.evidence_decoder
                    self.assertTrue(all(v.grad is None for v in dec.frozen.parameters()))
                    w = dec.masks[task][-1].weight
                    self.assertGreater(float(w.grad.abs().sum()),0.)
                    with torch.no_grad():
                        w.add_(w.grad,alpha=-.01)
                    net.zero_grad(set_to_none=True)
                    net(**args)["output"].mean().backward()
                    self.assertGreater(float(dec.prompt[-1].weight.grad.abs().sum()),0.)
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                del old
                save(net,tmp,settings)
                other,_ = open_checkpoint(tmp,device)
                for k,v in net.evidence_decoder.state_dict().items():
                    torch.testing.assert_close(v,other.evidence_decoder.state_dict()[k],rtol=0,atol=0)
                with self.assertRaises(ValueError):
                    warm_start(other,tmp,dict(settings,tuning=dict(asdict(tune),evidence_decoder=3-num)))
                # Production save path must carry frozen parameters and running statistics too.
                cfg = dict(settings,smoke=False)
                save(net,tmp,cfg)
                with torch.no_grad():
                    other.evidence_decoder.frozen["land"].mean.zero_()
                restore(other,tmp,dict(cfg,spec=net.backbone.spec,version=1,tasks=["segment","change","detect"]))
                torch.testing.assert_close(net.evidence_decoder.frozen["land"].mean,
                                           other.evidence_decoder.frozen["land"].mean)
                del other,net,dec
