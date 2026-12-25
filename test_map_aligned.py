import unittest

import numpy as np
import torch

from scripts.map_aligned import decoder, features, fractions, objective


class AlignedTests(unittest.TestCase):
    def test_guided_followup_protects_confident_and_distant_pixels(self):
        from scripts import map_guided_review as review
        self.assertEqual(set(review.IDS).intersection(review.pilot.IDS),set())
        self.assertEqual(sorted(review.IDS+review.pilot.IDS),list(range(200)))
        z=np.full((24,24),-.1)
        z[6:18,6:18]=.1
        z[6,10]=1.
        black=np.zeros((24,24,3),np.uint8)
        out=review.boundary_edits(z,black)
        self.assertTrue(out["boundary"][6,10] and out["boundary"][12,12])
        self.assertFalse(out["boundary"][6,11])
        isolated=black+128
        isolated[6,11]=0
        np.testing.assert_array_equal(review.boundary_edits(z,isolated)["boundary"],z>=0)
        np.testing.assert_array_equal(review.boundary_edits(z,isolated)["smooth"],out["smooth"])

    def test_ignored_and_mixed_classes(self):
        y=torch.full((1,8,8),255,dtype=torch.uint8)
        y[0,0,:4]=2
        y[0,1,:2]=7
        y[0,1,2:4]=0
        h=fractions(y)
        self.assertEqual(h.sum().item(),.5)
        self.assertEqual(h[0,2,0,0].item(),.25)
        self.assertEqual(h[0,7,0,0].item(),.125)
        self.assertEqual(h[0,0,0,0].item(),.125)
        z=torch.zeros_like(h,requires_grad=True)
        objective(z,h).backward()
        self.assertTrue(z.grad[:,:,0,0].abs().sum()>0)
        self.assertEqual(z.grad[:,:,1,:].abs().sum().item(),0)
        self.assertEqual(objective(z,h*0).item(),0)

    def test_matched_rgb_feature_grid(self):
        torch.set_num_threads(2)
        x=torch.zeros(2,3,64,96)
        x[:,:,8:16,24:32]=1
        z=torch.randn(2,32,8,12)
        a=features(x,z,"rgb")
        b=features(x,z,"rgb_vae")
        torch.testing.assert_close(a[:,:48],b[:,:48])
        self.assertTrue((a[:,:48,1,3]==1).all())
        self.assertEqual(int(a[:,48:].abs().sum()),0)
        torch.testing.assert_close(b[:,48:],z/3)
        with self.assertRaises(ValueError):
            features(x,z.flip(1).transpose(-1,-2),"rgb")
        model=decoder()
        pred=model(b)
        self.assertEqual(pred.shape,(2,11,16,24))
        hist=fractions(torch.randint(0,11,(2,64,96)))
        objective(pred,hist).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
