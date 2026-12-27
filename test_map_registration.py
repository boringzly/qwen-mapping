from unittest import TestCase

import numpy as np
import torch

from qwen_rs import code_loss
from qwen_rs.map_registration import targets, weights, loss
from scripts.land_detail import histogram
from scripts.land_registration import labels


class MapRegistration(TestCase):
    def test_shared_footprint(self):
        y = np.zeros((512,512),np.uint8)
        y[123:151,99:104] = 6
        y[124,106] = 255
        immutable = y.copy()
        for shift in ((4,8),(-3,-2),(-6,-1),(0,0),(21,-23)):
            for accepted in (False,True):
                est = dict(accepted=accepted,offset=shift)
                pair = targets(y,est,[-6,-1])
                np.testing.assert_array_equal(pair,labels(y,est,[-6,-1])[[0,2]])
                self.assertTrue(np.array_equal(pair[0]==255,pair[1]==255))
        np.testing.assert_array_equal(y,immutable)

    def test_relative_translation(self):
        y = np.ones((512,512),np.uint8)
        y[30,100] = 6
        a,b = targets(y,dict(accepted=True,offset=(-10,4)),(-6,-1))
        self.assertEqual(a[30,100],6)
        self.assertEqual(b[26,105],6)
        self.assertEqual(b[30,100],1)
        self.assertTrue((b[-10:]==255).all())

    def test_weight_only_on_thin_mixed_cells(self):
        y = torch.ones(1,2,512,512,dtype=torch.uint8)
        y[:,1,:,91] = 6
        y[:,1,:,252:] = 4
        y[:,:,0,91] = 255
        a,b,c = weights(y)
        self.assertTrue((a[:,:,1:]==1).all())
        self.assertTrue((b[:,:,1:,11]==4).all() and (c[:,:,1:,11]==8).all())
        self.assertTrue((c[:,:,:,31]==4).all())
        self.assertTrue(all(v[0,0,0,11]==0 for v in (a,b,c)))

    def test_control_matches_old_objective(self):
        torch.manual_seed(4)
        y = torch.randint(0,11,(2,2,512,512),dtype=torch.uint8)
        y[:,:,:9,:] = 255
        z = torch.randn(2,32,64,64,requires_grad=True)
        goal = torch.randn_like(z)
        for i,w in enumerate(weights(y)[:2]):
            ref = code_loss.objective("code_boundary",None,z,goal,code_loss.supervision(histogram(y[:,i])))
            torch.testing.assert_close(loss(z,goal,w),ref,rtol=0,atol=0)
        loss(z,goal,w).backward()
        self.assertTrue((z.grad[:,:,:2,:]==0).all() and z.grad.abs().sum()>0)

    def test_void_and_mismatched_support(self):
        x = torch.full((1,2,512,512),255,dtype=torch.uint8)
        t = torch.randn(1,32,64,64,requires_grad=True)
        for w in weights(x):
            self.assertEqual(loss(t,torch.zeros_like(t),w).item(),0.)
        x[0,0,0,0] = 1
        with self.assertRaises(ValueError):
            weights(x)
        with self.assertRaises(ValueError):
            targets(np.ones((512,512),np.uint8)*12,dict(accepted=False),(0,0))
