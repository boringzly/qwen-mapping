from dataclasses import asdict
from tempfile import TemporaryDirectory
import unittest

import torch
from qwen_rs.backbone import Tuning
from qwen_rs.runtime import build, save, warm_start, open_checkpoint
from qwen_rs.map_refiner import MapRefiner, refine_loss, proposal_loss


class RefineTest(unittest.TestCase):
    def test_single_branches(self):
        torch.set_num_threads(2)
        device = torch.device("cpu")
        base = Tuning(native_fusion=True,query_decoder=True,semantic_bridge=True,
                      change_decoder=True,evidence_decoder=2)
        kind = "tiny-dense"
        with TemporaryDirectory() as folder:
            net = build(kind,base,device)
            settings = dict(tuning=asdict(base),model=kind,smoke=True)
            save(net,folder,settings)
            del net
            for mode,active in ((4,"segment"),(5,"change")):
                settings["tuning"]["evidence_decoder"] = mode
                model = build(kind,Tuning(**settings["tuning"]),device)
                warm_start(model,folder,settings)
                model.train()
                for task,n in (("segment",1),("change",2)):
                    result = model(images=torch.randn(n,3,64,64),prompt="水域",supervise=task,
                                   native=torch.randint(256,(n,3,64,64),dtype=torch.uint8))
                    self.assertEqual(task==active,"refinement" in result)
                    loss = result["output"].mean()
                    if task==active:
                        loss = loss+refine_loss(result,dict(target=torch.zeros_like(result["output"])))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                del result,loss,model

    def test_matched_paths(self):
        paths = {}
        for mode in (3,4,5):
            torch.manual_seed(42)
            m = MapRefiner(64,mode)
            paths[mode] = m.state_dict()
            if mode!=3:
                task = "change" if mode==4 else "segment"
                sentinel = torch.ones(1)
                pred,terms = m(task,sentinel,None,None,None,None)
                self.assertIs(pred,sentinel)
                self.assertIsNone(terms)
        self.assertFalse(paths[4].keys() & paths[5].keys())
        combined = paths[4]|paths[5]
        self.assertEqual(paths[3].keys(),combined.keys())
        for k in combined:
            torch.testing.assert_close(combined[k],paths[3][k],atol=0,rtol=0)

    def test_unknown(self):
        z = torch.zeros(1,1,2,2,requires_grad=True)
        t = -torch.ones(1,1,9,13)
        self.assertEqual(proposal_loss(z,t).item(),0)
        t[...,8,12] = 1
        t[...,:8,:8] = 0
        proposal_loss(z,t).backward()
        self.assertLess(z.grad[0,0,1,1],0)
        self.assertGreater(z.grad[0,0,0,0],0)
        self.assertEqual(z.grad[0,0,0,1],0)

    def test_upgrade(self):
        torch.set_num_threads(2)
        torch.manual_seed(712)
        d = torch.device("cpu")
        tune = Tuning(native_fusion=True,query_decoder=True,semantic_bridge=True,
                      change_decoder=True,evidence_decoder=2)
        kind = "tiny-dense"
        old = build(kind,tune,d).eval()
        settings = dict(tuning=asdict(tune),model=kind,smoke=True)
        with TemporaryDirectory() as folder:
            save(old,folder,settings)
            settings["tuning"]["evidence_decoder"] = 3
            net = build(kind,Tuning(**settings["tuning"]),d)
            warm_start(net,folder,settings)
            for task in ("segment","change","detect"):
                n = 2 if task=="change" else 1
                args = dict(images=torch.randn(n,3,64,64),native=torch.randint(256,(n,3,67,79),dtype=torch.uint8),
                            prompt="水域",supervise=task,paired_prompt="林地" if task=="segment" else None)
                net.eval()
                with torch.no_grad():
                    torch.testing.assert_close(net(**args)["output"],old(**args)["output"],rtol=0,atol=0)
                if task=="detect":
                    continue
                net.train()
                net.zero_grad(set_to_none=True)
                sample = net(**args)
                t = torch.zeros_like(sample["output"])
                t[...,31:33,23:25] = 1
                inputs = dict(target=t)
                z = sample["output"].mean()
                if task=="segment":
                    inputs.update(paired_target=1-t,land_target=t.long())
                    z = z+sample["paired"]["output"].mean()
                (z+refine_loss(sample,inputs)).backward()
                m = net.evidence_decoder.refiner
                heads = (m.map_mix,m.land,m.boundary) if task=="segment" else (m.objectness,m.refine)
                for head in heads:
                    self.assertGreater(head[-1].weight.grad.abs().sum().item(),0)
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()))
                self.assertTrue(all(p.grad is None for p in net.evidence_decoder.frozen.parameters()))
            save(net,folder,settings)
            restored,_ = open_checkpoint(folder,d)
            self.assertEqual(restored.evidence_decoder.mode,3)
