import unittest
from itertools import product

import numpy as np

from scripts.mask_limits import bound, limits, land_counts


class MaskChoice(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(34)
        for _ in range(30):
            gold = rng.integers(1,501,5)
            gold[0] = 0
            t = rng.integers(0,1+gold[:,None],(5,3))
            f = rng.integers(0,501,(5,3))
            expected = max(t[range(5),c].sum()/(gold.sum()+f[range(5),c].sum())
                           for c in product(range(3),repeat=5))
            self.assertEqual(bound(t,f,gold),expected)

    def test_imagewise_iou_is_not_optimal(self):
        t = np.array([[2,5],[0,0]])
        f = np.array([[0,9],[1,2]])
        gold = np.array([1+4,1000])
        # With a large unavoidable miss, the higher TP can be preferable.
        self.assertEqual(bound(t,f,gold),5/1015)
        self.assertEqual(bound(np.zeros_like(t),f,gold),0)

    def test_small_and_blank(self):
        counts = np.array([[[0,3,0],[0,1,0]],[[1,0,1],[0,0,2]],[[0,3,2],[0,4,2]]])
        result = limits(counts)
        self.assertEqual(result["mask"],1/8)
        self.assertEqual(result["with_empty"],1/4)
        for k in ("common_misses","common_false_images","can_half"):
            self.assertEqual(result[k],1)

    def test_ignore_and_disagreement(self):
        y = np.array([[1,1,0],[0,0,255]])
        x = np.array([[[0,1,1],[0,0,1]], [[0,0,1],[0,1,1]]])
        counts,fn,fp = land_counts(x,y,1)
        np.testing.assert_array_equal(counts,[[1,1,1],[0,2,2]])
        self.assertEqual((fn,fp),(1,1))

    def test_refuse_mismatch(self):
        with self.assertRaises(ValueError):
            limits(np.array([[[0,1,1],[1,0,1]]]))
        for g in (np.array([0]),np.array([2**24]),np.array([1.])):
            with self.assertRaises(ValueError):
                bound(np.array([[0]]),np.array([[0]]),g)

    def test_full_size(self):
        t = np.full((22248,2),262144,np.int32)
        self.assertEqual(bound(t,t,2*t[:,0]),1/3)
