"""Exercise all native loss arms, NoData and hard negative mining on CPU."""
import unittest
import torch
from torch.nn import functional as F

from qwen_rs.map_objectives import additional,STUDIES
from qwen_rs.raster import RasterHead


class MapLossTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(97)

    def test_arms(self):
        for k in (2,11):
            truth=torch.zeros((1,65,73),dtype=torch.long)
            truth[:,3:6,7:10]=1
            if k==11:
                truth[:,26:30,8:60]=6
            truth[:,-2:]=255
            valid=truth!=255
            for mode in STUDIES:
                z=torch.randn(1,k,65,73,requires_grad=True)
                ce=F.cross_entropy(z,truth,ignore_index=255,reduction="none")
                loss=additional(mode,z.softmax(1)*valid[:,None],truth.masked_fill(~valid,0),valid,ce)
                active=mode in (("major","roads","border","joint") if k==11 else
                                ("tiny","quiet","balanced","change_edge","joint"))
                self.assertEqual(loss.item()>0,active)
                if active:
                    loss.backward()
                    self.assertTrue(z.grad.isfinite().all() and z.grad.abs().sum()>0)
                    self.assertEqual(int(z.grad[:,:,-2:].count_nonzero()),0)

    def test_no_label_or_background(self):
        for k in (2,11):
            z=torch.randn(1,k,41,43)
            y=torch.zeros(1,41,43,dtype=torch.long)
            valid=y.bool()
            for mode in STUDIES:
                self.assertEqual(float(additional(mode,z.softmax(1),y,valid,valid.float())),0.)
            if k==2:
                self.assertGreater(float(additional("quiet",z.softmax(1),y,~valid,valid.float())),0.)
                self.assertEqual(float(additional("tiny",z.softmax(1),y,~valid,valid.float())),0.)

    def test_both_heads(self):
        rgb=torch.randn(1,3,63,71)
        features=torch.randn(1,64,16,18)
        for arm in ("onepass","categorical"):
            head=RasterHead(arm)
            for target in ("change","land"):
                head.zero_grad()
                if target=="land":
                    inputs=dict(land_target=torch.randint(11,(1,1,63,71)))
                    aux=dict(raster_inputs=(torch.randn(1,11,16,18),features,rgb))
                else:
                    inputs=dict(target=torch.randint(2,(1,1,63,71)).float())
                    aux=dict(raster_context=head.condition(torch.randn(1,1,63,71),features,rgb))
                loss=head.loss(aux,inputs,"joint")
                loss.backward()
                self.assertTrue(loss.isfinite() and head.out[int(target=="change")].weight.grad.abs().sum()>0)


if __name__=="__main__":
    unittest.main()
