import copy
import unittest

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from qwen_rs.land_hierarchy import ARMS,PARENT,Hierarchy,aggregate,auxiliary,cell_loss
from qwen_rs.landcover import remap


class MockDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.core = nn.Module()
        self.backbone.core.fine = nn.Sequential(nn.Conv2d(3,32,1),nn.SiLU(),nn.Conv2d(32,44,1),nn.PixelShuffle(2))

    def forward(self,x,*unused):
        return self.backbone.core.fine(x)


class TestHierarchy(unittest.TestCase):
    def test_collapse(self):
        z = torch.randn(2,31,4,5,dtype=torch.float64)*30
        p = z.softmax(1)
        out = torch.zeros(2,11,4,5,dtype=p.dtype)
        for i,k in enumerate(PARENT):
            out[:,k]+=p[:,i]
        torch.testing.assert_close(aggregate(z).softmax(1),out)
        self.assertEqual(PARENT[19],6)
        self.assertEqual(PARENT[0],0)

    def test_mixed_cells(self):
        y = torch.randint(31,(2,16,24))
        y[0,:3]=255
        y[1,:,14:]=255
        z = torch.randn(2,31,4,6,requires_grad=True)
        a = cell_loss(z,y)
        b = F.cross_entropy(F.interpolate(z,scale_factor=4,mode="nearest"),y,ignore_index=255)
        torch.testing.assert_close(a,b)
        for u,v in zip(torch.autograd.grad(a,z),torch.autograd.grad(b,z),strict=True):
            torch.testing.assert_close(u,v)

    def test_sibling_only(self):
        z = torch.randn(1,31,3,3,requires_grad=True)
        y = torch.ones(1,12,12,dtype=torch.uint8)
        self.assertEqual(PARENT[1],PARENT[2])
        torch.testing.assert_close(auxiliary("hier_broad",z,y,y),auxiliary("hier_broad",z,y,2*y))
        self.assertNotEqual(auxiliary("hier_fine",z,y,y).item(),auxiliary("hier_fine",z,y,2*y).item())
        self.assertGreaterEqual(auxiliary("hier_fine",z,y,y),auxiliary("hier_broad",z,y,y))
        y.fill_(255)
        for mode in ARMS:
            value = auxiliary(mode,z,y,y)
            self.assertEqual(value.item(),0)
            self.assertEqual(torch.autograd.grad(value,z)[0].abs().sum().item(),0)

    def test_inference_excludes_auxiliary(self):
        old = MockDecoder()
        x = torch.randn(2,3,8,8)
        model = Hierarchy(copy.deepcopy(old))
        z,aux = model(x,None,None,None)
        torch.testing.assert_close(z,old(x),rtol=0,atol=0)
        torch.testing.assert_close(aggregate(aux).softmax(1),torch.ones_like(z[:,:,:8,:8])/11)
        model.eval()
        with torch.no_grad():
            model.aux.weight.fill_(float("nan"))
        torch.testing.assert_close(model(x,None,None,None),old(x),rtol=0,atol=0)

    def test_frozen_window(self):
        from scripts import land_registration as reg, land_children as cache
        a = np.tile(np.arange(512)%31,(512,1)).astype(np.uint8)
        a[32:128,13:79]=255
        r = dict(accepted=True,offset=[2,-3])
        y = remap(a)
        c = reg.labels(a,r,[1,-1])[2]
        b = reg.labels(y,r,[1,-1])[2]
        cache.validate(c,b)
        with self.assertRaises(ValueError):
            cache.validate(c,np.roll(b,1,axis=1))
        with self.assertRaises(ValueError):
            cache.load(dict(split="val",dataset="land-cover-v2"),{})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            aggregate(torch.zeros(2,11,12,12))
        with self.assertRaises(ValueError):
            cell_loss(torch.zeros(2,31,4,4),torch.zeros(2,15,16))


if __name__=="__main__":
    unittest.main()
