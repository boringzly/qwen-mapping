import unittest

import numpy as np

from scripts.change_visibility import contrast, rank_band


class VisibilityTest(unittest.TestCase):
    def test_window_matches_direct_and_exchange(self):
        rng = np.random.default_rng(19)
        a,b = rng.integers(0,256,(2,13,11,3),dtype=np.uint8)
        delta = np.abs(a.astype(float)-b).sum(-1)
        padded = np.pad(delta,4,mode="edge")
        direct = np.array([[padded[i:i+9,j:j+9].sum() for j in range(11)] for i in range(13)])
        np.testing.assert_array_equal(contrast([a,b]),direct)
        np.testing.assert_array_equal(contrast([b,a]),direct)
        np.testing.assert_array_equal(contrast([a,a]),np.zeros((13,11)))

    def test_midrank_and_ties(self):
        r = np.arange(100).reshape(10,10)
        self.assertEqual(rank_band(r,r>=90),"high")
        self.assertEqual(rank_band(r,r==50),"middle")
        self.assertEqual(rank_band(r,(r==89)|(r==90)),"high")
        self.assertEqual(rank_band(r,(r==49)|(r==50)),"low")
        self.assertEqual(rank_band(r*0,r>80),"low")
        with self.assertRaises(ValueError):
            rank_band(r,r<0)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            contrast([np.zeros((11,11,3),np.uint8),np.zeros((11,10,3),np.uint8)])
