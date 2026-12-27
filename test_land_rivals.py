import unittest

import torch
from torch.nn import functional as F

from qwen_rs.land_rivals import interiors, weights, ranking, ARMS
from scripts.land_detail import histogram


class RivalTests(unittest.TestCase):
    def test_complete_neighborhood(self):
        y = torch.zeros((2,14,14),dtype=torch.uint8)
        y[0,6,6] = 3
        y[1,6,6] = 255
        ids,keep = interiors(histogram(y))
        expected = torch.zeros_like(keep)
        expected[:,1:6,1:6] = True
        expected[:,2:5,2:5] = False
        self.assertTrue(torch.equal(keep,expected))
        self.assertTrue((ids[keep]==0).all())

    def test_excludes_interfaces(self):
        y = torch.ones((1,10,16),dtype=torch.uint8)
        y[:,:,8:] = 2
        ids,keep = interiors(histogram(y))
        self.assertEqual(keep.sum().item(),12)
        self.assertFalse(keep[:,:,3:5].any())
        self.assertEqual(ids[keep].sum().item(),18)

    def test_tile_and_class(self):
        ids = torch.zeros(2,16,16,dtype=torch.int64)
        ids[0,:4] = 2
        ids[1,0] = 2
        keep = torch.ones_like(ids,dtype=torch.bool)
        pixel,balanced = weights(ids,keep).values()
        self.assertAlmostEqual(pixel[0].sum().item(),.5)
        mass = [balanced[i][ids[i]==k].sum() for i in range(2) for k in [0,2]]
        torch.testing.assert_close(torch.stack(mass),torch.tensor([1.,1.,1.,.25])/3.25)
        self.assertEqual(set(weights(ids,keep)),set(ARMS))

    def test_empty_support(self):
        ids,keep = interiors(histogram(torch.full((2,12,12),255,dtype=torch.uint8)))
        z = torch.randn(2,11,6,6,requires_grad=True)
        for w in weights(ids,keep).values():
            loss = ranking(z,ids,w)
            self.assertEqual(loss.item(),0.)
            loss.backward()
            self.assertFalse(z.grad.any())

    def test_only_strongest_wrong_class(self):
        z = torch.tensor([1.,4.,-2.,2.]+[0.]*7).reshape(1,11,1,1).requires_grad_()
        for j,d,k in [(1,-2.,3),(2,6.,1)]:
            z.grad = None
            v = ranking(z,torch.full((1,1,1),j),torch.ones(1,1,1))
            torch.testing.assert_close(v,F.softplus(torch.tensor(d)))
            v.backward()
            self.assertEqual(torch.count_nonzero(z.grad).item(),2)
            self.assertLess(z.grad[0,j].item(),0.)
            self.assertGreater(z.grad[0,k].item(),0.)

    def test_validity(self):
        with self.assertRaises(ValueError):
            interiors(torch.empty(1,10,5,5))
        with self.assertRaises(ValueError):
            weights(torch.zeros(1,2,2),torch.ones(1,2,2))
        with self.assertRaises(ValueError):
            ranking(torch.zeros(1,11,1,1),torch.ones(1,2,2),torch.ones(1,2,2))
