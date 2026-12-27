import unittest

import numpy as np

from scripts.land_consensus import diagnose, aggregate
from scripts.mask_limits import land_counts


class SharedErrors(unittest.TestCase):
    def test_absent_ignore_and_other(self):
        y = np.array([[1,1,255,2]],np.uint8)
        x = np.array([[[0,2,1,2]],[[0,3,1,2]],[[0,4,1,2]]],np.uint8)
        n,(miss,same,extra) = diagnose(x,y,1)
        self.assertEqual((n,miss.sum(),same.sum(),extra.sum()),(2,2,1,0))
        self.assertEqual((miss[3,0],miss[3,4],same[3,0]),(1,1,1))
        n,(miss,same,extra) = diagnose(x,y,3)
        self.assertEqual((n,extra.sum()),(0,0))
        x[:,:,3] = 3
        self.assertEqual(diagnose(x,y,3)[1][2,3,2],1)

    def test_union_radius(self):
        y = np.ones((1,10),np.uint8)
        x = np.zeros((3,1,10),np.uint8)
        x[1,0,0] = 1
        n,(miss,same,extra) = diagnose(x,y,1)
        self.assertEqual(n,10)
        np.testing.assert_array_equal(miss.sum(1),[2,6,1,0])
        np.testing.assert_array_equal(same,miss)
        self.assertFalse(extra.any())

    def test_false_distance(self):
        y = np.full((12,12),4,np.uint8)
        y[0,0] = 1
        x = np.ones((3,12,12),np.uint8)
        x[1,2,0] = 0
        n,(miss,same,extra) = diagnose(x,y,1)
        np.testing.assert_array_equal(extra[:,4],[7,72,63,0])
        self.assertEqual((n,miss.sum(),same.sum()),(1,0,0))

    def test_reconcile(self):
        rng = np.random.default_rng(22)
        for _ in range(20):
            y = rng.integers(0,6,(20,20),dtype=np.uint8)
            y[::4] = 255
            x = rng.integers(0,6,(5,20,20),dtype=np.uint8)
            _,fn,fp = land_counts(x,y,1)
            n,(miss,same,extra) = diagnose(x,y,1)
            self.assertEqual((n,miss.sum(),extra.sum()),((y==1).sum(),fn,fp))
            self.assertTrue((same<=miss).all())
            self.assertEqual(same.sum(),((y==1)&(x[0]!=1)&(x==x[0]).all(0)).sum())

    def test_support(self):
        x = np.zeros((3,1,1),np.uint8)
        gold = np.ones((1,1),np.uint8)
        parts = [diagnose(x,gold,1)]*80+[diagnose(x,x[0],1)]*20
        row = dict(gold=80,shared_fn=80,shared_fp=0)
        self.assertEqual(aggregate(parts,1,row)["fn"],[0,0,0,80])
        with self.assertRaises(ValueError):
            aggregate(parts,1,{**row,"shared_fn":81})
        with self.assertRaises(ValueError):
            diagnose(x,gold,0)
        with self.assertRaises(ValueError):
            diagnose(x,gold*12,1)
