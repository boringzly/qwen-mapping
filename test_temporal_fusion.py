import random
import unittest
from copy import deepcopy

import numpy as np
import torch

from qwen_rs.temporal_fusion import ARMS, TemporalFusion, neighbor_difference, temporal_pair
from scripts import temporal_train as study
from scripts import temporal_eval as evaluation


class TemporalTests(unittest.TestCase):
    def test_chunks_and_stale_counts(self):
        ids = [i for part in range(evaluation.PARTS)
               for _,idx in evaluation.chunks(range(22248),part) for i in idx]
        self.assertEqual(sorted(ids),list(range(22248)))
        row = dict(images=["a","b"],size=[512,512])
        record = dict(i=0,key=study.key(row),counts={k:[1,2,3,4,512**2] for k in ARMS})
        data = dict(config={"abc":1},records=[record])
        evaluation.verify(data,[0],[row],data["config"])
        with self.assertRaises(ValueError):
            evaluation.verify(data,[0],[row],{"abc":0})
        bad = deepcopy(data)
        bad["records"][0]["counts"]["match"][1] = 512**2
        with self.assertRaises(ValueError):
            evaluation.verify(bad,[0],[row],data["config"])
        with self.assertRaises(ValueError):
            evaluation.verify(data,[0],[dict(row,images=["b","a"])],data["config"])

    def test_half_cell_offsets(self):
        y,x = np.mgrid[:64,:64]
        feature = np.broadcast_to((2*x+8*y).astype(np.float16),(2,3,64,64))
        for r,c in ((0,0),(0,1),(1,0),(1,1),(63,63),(64,64)):
            crop = study.vision_crop(feature,r,c)
            self.assertEqual(crop.dtype,np.float16)
            np.testing.assert_array_equal(crop[0,0],2*x[:32,:32]+8*y[:32,:32]+c+4*r)
        with self.assertRaises(ValueError):
            study.vision_crop(feature,65,0)

    def test_crop_budget(self):
        for side in (512,1024):
            image = np.zeros((2,side,side,3),np.uint8)
            plane = np.arange((side//8)**2).reshape(side//8,side//8)
            channels = np.broadcast_to(plane.astype(np.float16),(2,32,side//8,side//8))
            mask = np.zeros((side,side),np.uint8)
            for positive in (False,True):
                if positive:
                    mask[800:832,500:544] = 1
                for seed in range(12):
                    i,j = study.crop_origin(mask,random.Random(seed))
                    _,z,y = study.base.crop(image,channels,mask,random.Random(seed))
                    np.testing.assert_array_equal(channels[:,:,i:i+64,j:j+64],z)
                    np.testing.assert_array_equal(mask[i*8:i*8+512,j*8:j*8+512],y)

    def test_registration(self):
        a = torch.eye(16).view(1,16,4,4)
        b = a.roll(1,dims=-1)
        moved = neighbor_difference(a,b)
        self.assertEqual(moved[:,:,:,:-1].abs().max().item(),0)
        self.assertGreater(moved[:,:,:,-1].abs().max().item(),0)
        x = torch.cat([a,b],0).requires_grad_(True)
        r = temporal_pair(x,True)
        self.assertTrue(torch.equal(r,temporal_pair(x.flip(0),True)))
        # The reverse lookup cannot cross the left edge. Only interior columns match both ways.
        self.assertTrue(torch.equal(r[:,:16,:,1:-1],(a-b).abs()[:,:,:,1:-1]*.5))
        self.assertTrue(torch.equal(r[:,:16,:,[0,-1]],(a-b).abs()[:,:,:,[0,-1]]*.75))
        r.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(temporal_pair(torch.cat([a,a]),True)[:,:16].abs().max().item(),0)

    def test_equal_capacity_and_swap(self):
        torch.manual_seed(21)
        nets,_ = study.initialize()
        self.assertEqual(len({sum(p.numel() for p in m.parameters()) for m in nets.values()}),1)
        ref = nets["qwen"].state_dict()
        for m in nets.values():
            m.eval()
            self.assertTrue(all(torch.equal(ref[k],v) for k,v in m.state_dict().items()))
        x = torch.randint(0,256,(2,2,64,64,3),dtype=torch.uint8)
        z,v = torch.randn(2,2,32,8,8),torch.randn(2,2,2048,4,4)
        pred = study.predict(nets,x,z,v)
        rev = study.predict(nets,x.flip(1),z.flip(1),v.flip(1))
        for k in ARMS:
            self.assertTrue(torch.equal(pred[k],rev[k]))
        with self.assertRaises(ValueError):
            study.inputs(x,z,v[:,:,:,:,1:])
        with self.assertRaises(ValueError):
            nets["qwen"](*study.inputs(x,z,v)["joint"])
        with self.assertRaises(ValueError):
            TemporalFusion("future")
