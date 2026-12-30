import unittest
from dataclasses import asdict
from tempfile import TemporaryDirectory

import torch
from qwen_rs.backbone import Tuning
from qwen_rs.runtime import build, save, warm_start, open_checkpoint, params
from qwen_rs.geo import cell_loss, rescue_loss
from qwen_rs.map_refiner import refine_loss


class GeoTest(unittest.TestCase):
    def test_sparse(self):
        t = torch.full((1,1,35,43),-1.)
        for kind in ("void","single","empty"):
            near = torch.zeros(1,1,9,11,requires_grad=True)
            wide = torch.zeros(1,1,3,3,requires_grad=True)
            raw = torch.full_like(t,-3.,requires_grad=True)
            if kind=="single":
                t[...,-1,-1] = 1.
            if kind=="empty":
                t.zero_()
            loss = rescue_loss(dict(base=raw.detach(),near=near,wide=wide,rescue=raw),t)
            loss.backward()
            for x in (near,wide,raw):
                self.assertTrue(torch.isfinite(x.grad).all())
                if kind=="void":
                    self.assertEqual(x.grad.abs().sum(),0)
                elif kind=="single":
                    self.assertLess(x.grad[...,-1,-1],0)
                else:
                    self.assertGreater(x.grad.sum(),0)
        with self.assertRaises(ValueError):
            cell_loss(near,t,8)

    def test_mode4_upgrade(self):
        torch.set_num_threads(2)
        torch.manual_seed(53)
        d = torch.device("cpu")
        tune = Tuning(native_fusion=True,query_decoder=True,semantic_bridge=True,
                      change_decoder=True,evidence_decoder=4)
        kind = "tiny-dense"
        old = build(kind,tune,d).eval()
        settings = dict(tuning=asdict(tune),model=kind,smoke=True)
        with TemporaryDirectory() as folder:
            save(old,folder,settings)
            settings["tuning"]["evidence_decoder"] = 6
            net = build(kind,Tuning(**settings["tuning"]),d)
            warm_start(net,folder,settings)
            m = net.evidence_decoder.geo
            self.assertIn("evidence_decoder.geo.encoder.bn1.running_mean",params(net,False))
            for task in ("detect","segment","change"):
                n = 2 if task=="change" else 1
                args = dict(images=torch.randn(n,3,64,64),native=torch.randint(256,(n,3,67,79),dtype=torch.uint8),
                            prompt="水域",supervise=task,paired_prompt="林地" if task=="segment" else None)
                net.eval()
                with torch.no_grad():
                    a,b = net(**args)["output"],old(**args)["output"]
                    if task=="change":
                        self.assertTrue(torch.equal(a>=0,b>=0))
                    else:
                        torch.testing.assert_close(a,b,rtol=0,atol=0)
                if task=="detect":
                    continue
                net.train()
                net.zero_grad(set_to_none=True)
                self.assertFalse(m.encoder.training)
                sample = net(**args)
                t = torch.zeros_like(sample["output"])
                t[...,31,23] = 1
                inputs = dict(target=t)
                z = sample["output"].mean()
                if task=="segment":
                    inputs.update(paired_target=1-t,land_target=t.long())
                    z = z+sample["paired"]["output"].mean()
                    heads = (m.semantic[-1],m.land[-1],m.edge)
                else:
                    self.assertTrue((sample["output"]>=sample["refinement"]["base"]).all())
                    heads = (m.near,m.wide[-1],m.pixel[-1])
                (z+refine_loss(sample,inputs)).backward()
                for head in heads:
                    self.assertGreater(head.weight.grad.abs().sum().item(),0)
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()))
                self.assertTrue(all(p.grad is None for p in m.encoder.parameters()))
            save(net,folder,settings)
            restored,_ = open_checkpoint(folder,d)
            net.eval()
            with torch.no_grad():
                torch.testing.assert_close(net(**args)["output"],restored(**args)["output"],rtol=0,atol=0)
