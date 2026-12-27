import unittest

import numpy as np
import torch

from qwen_rs.specialist import objective
from qwen_rs.temporal_balance import ARMS, positive_weight, balanced_objective
from scripts.temporal_balance_eval import packed, unpack, MODELS, routed


class BalanceTest(unittest.TestCase):
    def test_local_and_global(self):
        g = torch.zeros(1,128,128)
        g[0,:2,:20] = 1
        g[0,64:70,:40] = 1
        self.assertEqual(positive_weight(g,"sparse").item(),1.)
        w = positive_weight(g,"local")
        self.assertTrue((w[:,:64,:]==5).all())
        self.assertTrue((w[:,64:,:64]==1).all())

    def test_boundary(self):
        g = torch.zeros(2,64,64)
        g[:,:1,:40] = 1
        g[1,0,40] = 1
        for k in ("local","sparse"):
            self.assertEqual(positive_weight(g,k)[:,0,0].tolist(),[5.,1.])

    def test_matched(self):
        g = torch.zeros(2,64,64)
        g[0,4:6,2:4] = .75
        z = torch.randn(2,1,64,64)
        for k in ("control","local","sparse"):
            self.assertTrue(torch.allclose(objective(z,g),balanced_objective(z,g,k)))
        self.assertLess(balanced_objective(z,g,"equal"),objective(z,g))

    def test_empty_and_dense(self):
        for k in ARMS:
            for value in (0.,1.):
                z = torch.zeros(2,1,64,64,requires_grad=True)
                loss = balanced_objective(z,torch.full_like(z[:,0],value),k)
                loss.backward()
                self.assertTrue(torch.isfinite(z.grad).all())
                self.assertTrue((z.grad*(1-2*value)>0).all())

    def test_reject(self):
        with self.assertRaises(ValueError):
            positive_weight(torch.zeros(1,96,96),"local")
        with self.assertRaises(ValueError):
            balanced_objective(torch.rand(1,2,4,4),torch.rand(1,4,4),"equal")

    def test_packing(self):
        for n in (512,1024):
            gen = np.random.default_rng(42)
            images = {k:gen.random((n,n))>.8 for k in MODELS}
            stored = packed(images)
            self.assertTrue(np.array_equal(unpack(stored,[n,n]),np.stack(list(images.values()))))
            with self.assertRaises(Exception):
                unpack(stored[:-1],[n,n])

    def test_routing(self):
        q = np.tile([0,2,0,0,100],(22248,1))
        e = q.copy()
        e[:,1] = 0
        q[:2,1] = [0,1]
        self.assertEqual(routed(q,e,"both_open")[1],22247)
        self.assertEqual(routed(q,e,"large_open")[1],22246)
        with self.assertRaises(Exception):
            routed(q,e[:-1],"both_open")


if __name__ == "__main__":
    unittest.main()
