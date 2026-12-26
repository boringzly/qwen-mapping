from unittest import TestCase

import numpy as np

from qwen_rs.change_band import POLICIES, sources, select


class BandTests(TestCase):
    def test_thresholds(self):
        s = sources([0,1,2,3,4,20,21,2,1], [1,2,2,1,19,19,20,20,1],
                    [1,1,2,0,1,19,20,2,0], [2000]*9)
        np.testing.assert_array_equal(s["raw_band"], [0,0,1,0,1,0,0,0,1])
        np.testing.assert_array_equal(s["vote_band"], [0,2,2,0,0,0,0,2,0])
        np.testing.assert_array_equal(s["tiny_raw"], [0,2,2,1,0,0,0,2,1])

    def test_invariants(self):
        rng = np.random.default_rng(1226)
        for n in (100,1000,2048,10000,512**2):
            q, r = rng.integers(0, n//80+1, (2,5000))
            u = rng.integers(0, r+1)
            for i in sources(q,r,u,np.full_like(q,n)).values():
                a = np.choose(i,[q,r,u])
                np.testing.assert_array_equal(a>0,q>0)
                for scale in (100,1000):
                    self.assertFalse(np.any((a*scale>=n)&(q*scale<n)))
                np.testing.assert_array_equal(a[q*100>n],q[q*100>n])

    def test_masks(self):
        q, r, u = np.zeros((3,40,50),bool)
        q[0,:3] = r[1,0] = True
        for policy in POLICIES:
            x = select(policy,q,r,u)
            np.testing.assert_array_equal(x,r if policy=="tiny_raw" else q)
            self.assertFalse(np.shares_memory(x,q) or np.shares_memory(x,r))
        with self.assertRaises(ValueError):
            select("vote_band",q,u,r)
        for args in ((1,0,1,1000),(2,-1,0,1000),(1,1,0,0),(1.,1,1,1000),([1],1,1,1000)):
            with self.assertRaises(ValueError):
                sources(*args)
