import math
import unittest

import torch

from scripts import land_support as study


class TestTileLoss(unittest.TestCase):
    def test_ignored_and_partly_observed(self):
        # The single observed corner makes class 6 present across the tile.
        y = torch.full((1,2,4),255)
        y[0,1,0] = 6
        z = torch.zeros(1,11,1,2,requires_grad=True)
        bad,local = study.auxiliary(z,study.detail.histogram(y))
        self.assertAlmostEqual(float(bad.detach()),math.log(11/2),places=5)
        self.assertEqual(float(local.detach()),0.)
        (bad+local).backward()
        self.assertLess(z.grad[0,6,0,0],0)
        self.assertGreater(z.grad[0,4,0,0],0)
        self.assertEqual(float(z.grad[:,:,:,1].abs().sum()),0.)

    def test_native_log_and_threads(self):
        start = torch.get_num_threads()
        try:
            torch.set_num_threads(8)
            h = torch.zeros(8,11,256,256)
            h[:,0].fill_(1.)
            z = torch.zeros_like(h,requires_grad=True)
            for _ in range(8):
                bad,local = study.auxiliary(z,h)
                self.assertAlmostEqual(float(bad.detach()),math.log(11),places=5)
                (bad+local).backward()
                self.assertTrue(torch.isfinite(z.grad).all())
                self.assertEqual(torch.get_num_threads(),8)
        finally:
            torch.set_num_threads(start)

    def test_empty_ignore(self):
        h = torch.zeros(1,11,2,2)
        z = torch.randn_like(h,requires_grad=True)
        loss = sum(study.auxiliary(z,h))
        loss.backward()
        self.assertEqual(float(loss.detach()),0.)
        self.assertEqual(float(z.grad.abs().sum()),0.)

    def test_threshold_and_per_tile_presence(self):
        y = torch.zeros(2,4,4,dtype=torch.long)
        y[0].fill_(6)
        y[1].fill_(4)
        y[1,0,0] = 0
        h = study.detail.histogram(y)
        z = torch.zeros_like(h,requires_grad=True)
        bad,local = study.auxiliary(z,h)
        self.assertAlmostEqual(float(bad.detach()),math.log(11/2),places=5)
        self.assertAlmostEqual(float(local.detach()),1-(8/11+1)/(4/11+5),places=5)
        dl, = torch.autograd.grad(local,z,retain_graph=True)
        self.assertLess(dl[0,6].sum(),0)
        self.assertEqual(float(dl[1].abs().sum()),0.)
        bad.backward()
        self.assertLess(z.grad[0,6].sum(),0)
        self.assertGreater(z.grad[1,6].sum(),0)

    def test_factorial(self):
        y = torch.arange(2*8*8).view(2,8,8)%3
        h = study.detail.histogram(y)
        z = torch.randn_like(h)
        control,a,b,both = [study.objective(z,h,k) for k in study.ARMS]
        self.assertTrue(torch.equal(control,study.parent.objective(z,h,"edge")))
        self.assertGreater(a,control)
        self.assertGreater(b,control)
        torch.testing.assert_close(a+b-control,both)

    def test_no_validation_in_trainer(self):
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            study.train([dict(split="train")]*9099+[dict(split="val")],{})


if __name__=="__main__":
    unittest.main()
