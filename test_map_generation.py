"""CPU regression probes. The real encoder is exercised separately in the Docker preflight."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from qwen_rs.backbone import Tuning
from qwen_rs.aligned_flow import AlignedFlow
from qwen_rs.map_generation import LabelHead,hard_regions
from qwen_rs.runtime import build,save,open_checkpoint,warm_start


class MockBlock(nn.Linear):
    def forward(self,x):
        return super().forward(x[...,:1]).expand(-1,-1,1024)


class DummySatellite(nn.Module):
    def __init__(self):
        super().__init__()
        self.config=SimpleNamespace(num_register_tokens=4)
        self.layer=nn.ModuleList(MockBlock(1,1) for _ in range(24))
        for m in self.layer:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        self.requires_grad_(False).eval()

    def forward(self,rgb):
        t=torch.nn.functional.avg_pool2d(rgb.mean(1,keepdim=True),16).flatten(2).transpose(1,2)
        t=torch.cat((t[:,:5],t),1)
        for layer in self.layer:
            t=layer(t)
        return SimpleNamespace(last_hidden_state=t.expand(-1,-1,1024))


class MapGenerationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(44)

    def test_empty_and_tiny(self):
        t=torch.zeros(1,1,97,129)
        z=torch.full_like(t,-4.).requires_grad_()
        with torch.no_grad():
            z[:,:,18:46,70:102]=3
        hard_regions(z,t).backward()
        self.assertGreater(z.grad[...,25,87].item(),0)
        t[:,:,51,43]=1
        t[:,:,:4]=-1
        z.grad=None
        hard_regions(z,t).backward()
        self.assertLess(z.grad[...,51,43].item(),0)
        self.assertFalse(z.grad[:,:,:4].count_nonzero())
        self.assertEqual(hard_regions(z,-torch.ones_like(t)).item(),0)
        self.assertTrue(torch.isfinite(hard_regions(z[:,:,:7,:9],t[:,:,:7,:9])))

    def test_label_sampling(self):
        base=LabelHead("direct")
        denoise=LabelHead("diffusion")
        nn.init.normal_(base.denoise[-1].weight,std=.01)
        denoise.load_state_dict(base.state_dict(),strict=True)
        z=torch.randn(2,32,34,40)
        prior=torch.randn(2,1,67,79)
        a,aux=denoise("segment",z,prior,{})
        b,_=base("segment",z,prior,{})
        self.assertEqual(a.shape,prior.shape)
        self.assertGreater((b-a).abs().sum().item(),0)
        self.assertEqual(denoise.loss(aux,-torch.ones_like(prior)).item(),0.)
        denoise.loss(aux,torch.zeros_like(prior)).backward()
        self.assertGreater(denoise.denoise[0][0].weight.grad.abs().sum().item(),0)
        torch.manual_seed(13)
        rng=torch.random.get_rng_state()
        c,_=denoise("segment",z,prior,{})
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        torch.testing.assert_close(a,c,rtol=0,atol=0)

    @patch("qwen_rs.scene_time.visual_encoder",side_effect=lambda _:DummySatellite())
    def test_expanded_warm_start(self,_):
        self.check_extension("diffusion")

    @patch("qwen_rs.scene_time.visual_encoder",side_effect=lambda _:DummySatellite())
    def test_feedback_checkpoint(self,_):
        self.check_extension("feedback")

    def check_extension(self,mode):
        opts=dict(native_fusion=True,query_decoder=True,semantic_bridge=True,change_decoder=True,evidence_decoder=10)
        device=torch.device("cpu")
        tune=Tuning(**opts)
        old=build("tiny-dense",tune,device).eval()
        # The parent is a trained adapter. A fresh all-zero raster and readout
        # would intentionally block the tower gradient on the first step.
        land=old.evidence_decoder.scene_time.land
        nn.init.normal_(land.raster[-1].weight,std=.02)
        nn.init.normal_(land.fine[-1].weight,std=.02)
        settings=dict(tuning=asdict(tune),model="tiny-dense",smoke=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            save(old,folder,settings)
            opts.update(dino_layers=2,deep_fusion=True,fine_land=True,label_head=mode)
            settings["tuning"]=asdict(Tuning(**opts))
            net=build("tiny-dense",Tuning(**opts),device)
            warm_start(net,folder,settings)
            branch=net.evidence_decoder.scene_time
            for i,m in enumerate(branch.encoder.layer):
                self.assertEqual(m.weight.requires_grad,i>=22)
            for task in ("segment","change","detect"):
                n=2 if task=="change" else 1
                feed=dict(images=torch.randn(n,3,64,64),prompt="水域",supervise=task,
                          paired_prompt="林地" if task=="segment" else None,
                          native=torch.randint(256,(n,3,67,79),dtype=torch.uint8))
                net.eval()
                with torch.no_grad():
                    initial=net(**feed)
                    torch.testing.assert_close(initial["output"],old(**feed)["output"],rtol=0,atol=0)
                if task=="detect":
                    continue
                net.train()
                self.assertFalse(branch.encoder.training)
                pred=net(**feed)
                losses=pred["output"].square().mean()
                target=torch.zeros_like(pred["output"])
                if task=="segment":
                    target=target.repeat(2,1,1,1)
                else:
                    losses=losses+hard_regions(pred["output"],target)
                losses=losses+branch.generator.loss(pred["refinement"],target)
                losses.backward()
                head=branch.generator
                last=head.denoise[-1] if mode=="diffusion" else head.decode[-1]
                self.assertGreater(last.weight.grad.abs().sum().item(),0)
                if task=="segment":
                    for module in (branch.deep.fuse[-1],branch.detail.mask[-1],branch.encoder.layer[-1]):
                        self.assertGreater(module.weight.grad.abs().sum().item(),0,str(module))
                    self.assertIsNone(branch.encoder.layer[-3].weight.grad)
                    self.assertFalse(any(m._forward_hooks for m in branch.encoder.layer))
                net.zero_grad(set_to_none=True)
            save(net,folder/"new",settings)
            loaded,_meta=open_checkpoint(folder/"new",device)
            self.assertEqual(set(net.state_dict()),set(loaded.state_dict()))
            for key,t in net.state_dict().items():
                torch.testing.assert_close(t,loaded.state_dict()[key])

    def test_guidance(self):
        base=AlignedFlow(12,"flow")
        guided=AlignedFlow(12,"feedback")
        nn.init.normal_(base.decode[-1].weight,std=.05)
        guided.load_state_dict(base.state_dict(),strict=True)
        for task,b,feat in (("change",1,torch.randn(2,64,18,20)),("segment",2,(None,torch.randn(1,1024,8,8),None))):
            z=torch.randn(b,32,34,40)
            mask=torch.randn(b,1,67,79)
            text=torch.randn(b,12,requires_grad=True)
            state=torch.random.get_rng_state()
            a,_=base(task,z,mask,{},text,feat)
            y,aux=guided(task,z,mask,{},text,feat)
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            self.assertGreater((a-y).abs().max().item(),1e-5)
            self.assertEqual(guided.loss(aux,-torch.ones_like(mask)).item(),0.)
            target=torch.zeros_like(mask)
            target[:,:,7,11]=1
            target[:,:,:4]=-1
            loss=guided.loss(aux,target)
            (loss+y.square().mean()).backward()
            for v in (text,guided.align[task].weight,guided.update[0].weight,guided.mix.qkv.weight):
                self.assertTrue(v.grad.isfinite().all() and v.grad.abs().sum()>0)
            guided.zero_grad(set_to_none=True)
            # No truth, second prompt, or order of dates can affect the prediction.
            ref=feat.flip(0) if task=="change" else feat
            again,_=guided(task,z[:1],mask[:1],{},text[:1],ref)
            torch.testing.assert_close(y[:1],again,rtol=1e-4,atol=1e-5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Tuning(label_head="flow",evidence_decoder=10,query_decoder=True,semantic_bridge=True)
        with self.assertRaises(ValueError):
            Tuning(dino_layers=2)
        with self.assertRaises(ValueError):
            Tuning(label_head="untrained")


if __name__=="__main__":
    unittest.main()
