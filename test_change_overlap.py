import unittest

import numpy as np

from scripts.change_overlap import ballots, tally, ceiling, summarize


class ChangeOverlap(unittest.TestCase):
    def test_all_vote_patterns(self):
        patterns = np.unpackbits(np.arange(32,dtype=np.uint8)[:,None],axis=1)[:,3:].T[:,None]
        packed = np.packbits(patterns,axis=2)
        ordered = np.unpackbits(ballots(packed),axis=2)
        np.testing.assert_array_equal(ordered,np.sort(patterns,axis=0)[::-1])
        np.testing.assert_array_equal(ordered, np.unpackbits(ballots(packed[::-1]),axis=2))

    def test_shapes(self):
        for a in (np.empty((0,4,4),np.uint8),np.zeros((5,2,4)),np.zeros((5,0,0),np.uint8)):
            with self.assertRaises(ValueError):
                ballots(a)

    def test_bit_count(self):
        rng = np.random.default_rng(37)
        pred = rng.integers(0,2,(5,9,72),dtype=np.uint8)
        y = rng.integers(0,2,(9,72),dtype=np.uint8)
        p = np.packbits(pred,axis=2)
        got = tally(p,ballots(p),y)
        for row,m in zip(got,[*pred,*np.sort(pred,axis=0)[::-1]],strict=True):
            np.testing.assert_array_equal(row,[(m&y).sum(),(m>y).sum(),(m<y).sum(),y.sum(),y.size])

    def test_ceiling(self):
        # Three true pixels, one completely missed, one unavoidable false pixel.
        high = np.array([[2,4,1,3,8],[0,1,0,0,8]])
        low = np.array([[1,1,2,3,8],[0,0,0,0,8]])
        self.assertEqual(ceiling(high,low)["iou"],.5)
        self.assertEqual(ceiling(high,low,[low])["iou"],1.)
        self.assertEqual(ceiling(high,low,[np.array([[0,5,3,3,8],[0,0,0,0,8]])])["iou"],.5)

    def test_random_oracle(self):
        rng = np.random.default_rng(22)
        for _ in range(10):
            a = rng.integers(0,2,(7,2,24),dtype=np.uint8)
            y = rng.integers(0,2,(2,24),dtype=np.uint8)
            p = np.packbits(a[:5],axis=2)
            table = tally(p,ballots(p),y)[None]
            other = np.packbits(a[-5:],axis=2)
            extra = tally(other,ballots(other),y)[3:5,None]
            result = summarize(table,extra,np.array([True]))
            best = np.where(y,a.max(axis=0),a.min(axis=0))
            self.assertLessEqual((best&y).sum()/(best|y).sum(),result["relaxed"]["iou"])
            np.testing.assert_array_equal(table[0,7,0],((a[:5].sum(0)>=3)&y).sum())
