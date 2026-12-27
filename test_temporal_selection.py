import unittest

import numpy as np

from qwen_rs.temporal_selection import MODES, decisions, select


class TestTemporalSelection(unittest.TestCase):
    def test_cutoff_and_disagreement(self):
        q = np.array([0, 100, 100, 101, 101, 201, 101])
        e = np.array([201, 0, 100, 100, 101, 301, 0])
        r = decisions(q,e,np.full_like(q,10000))
        self.assertEqual(tuple(r),MODES)
        for k,expect in zip(MODES,([4,5],[3,4,5,6],[1,4,5],[1,3,4,5,6]),strict=True):
            self.assertEqual(np.flatnonzero(r[k]).tolist(),expect)

    def test_native_areas(self):
        for side in (512,1024):
            pixels = side**2
            n = pixels//100
            self.assertFalse(decisions(n,n+1,pixels)["large_confirmed"])
            self.assertTrue(decisions(n+1,n+1,pixels)["large_confirmed"])
            self.assertFalse(decisions(n+1,n,pixels)["large_confirmed"])

    def test_actual_masks_and_replay_agree(self):
        g = np.random.default_rng(20261227)
        q = g.random((24,100,100)) < g.random((24,1,1))*.025
        e = g.random(q.shape) < g.random((24,1,1))*.025
        counts = decisions(q.sum((1,2)),e.sum((1,2)),np.full(24,10000))
        for k in MODES:
            for i in range(len(q)):
                pred,take = select(k,q[i],e[i])
                self.assertEqual(take,counts[k][i])
                self.assertTrue(np.array_equal(pred,e[i] if take else q[i]))
                self.assertFalse(np.shares_memory(q,pred) or np.shares_memory(e,pred))

    def test_invalid_or_missing_data(self):
        for bad in ((1,2,0), (1,-1,20), (1,21,20), (1,0.,20), ([1],1,20)):
            with self.assertRaises(ValueError):
                decisions(*bad)
        a = np.zeros((2,2),bool)
        for bad in (("unknown",a,a), (MODES[0],a,a[:1]), (MODES[0],a,a.astype(int))):
            with self.assertRaises(ValueError):
                select(*bad)


if __name__=="__main__":
    unittest.main()
