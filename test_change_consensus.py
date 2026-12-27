import unittest

import numpy as np

from qwen_rs.change_consensus import reconcile


class TestConsensus(unittest.TestCase):
    def test_truth_table(self):
        rng = np.random.default_rng(123)
        for _ in range(48):
            masks = [rng.random((17,20))<p for p in (.65,.4,.5)]
            a,b,c = masks
            result = reconcile(*masks)
            voted = np.sum(masks,axis=0)>=2
            recovered = b | (a & c)
            for k,m in (("vote",voted),("restore",recovered)):
                np.testing.assert_array_equal(result[k],m if 0<m.sum()<=a.sum() else a)

    def test_restore_and_reject(self):
        a,b,c = (np.array([row],bool) for row in
                 ([1,1,1,1,0,0],[1,0,0,0,1,1],[1,1,0,0,0,1]))
        out = reconcile(a,b,c)
        np.testing.assert_array_equal(out["restore"],[[1,1,0,0,1,1]])
        np.testing.assert_array_equal(out["vote"],[[1,1,0,0,0,1]])

    def test_budget_empty_and_prior_fallback(self):
        a = np.array([[1,1,0,0]],bool)
        # With no supporting pixels, only the vote is empty. Restore stays at bounded.
        unchanged = reconcile(a,~a,np.zeros_like(a))
        np.testing.assert_array_equal(unchanged["restore"],~a)
        np.testing.assert_array_equal(unchanged["vote"],a)
        for b,c in ((~a,a),(a,~a)):
            for m in reconcile(a,b,c).values():
                np.testing.assert_array_equal(m,a)

    def test_wrong_area_or_grid(self):
        a = np.ones((10,10),bool)
        b = np.zeros_like(a)
        b[0,0] = True
        for inputs in ((a,b,a),(b,a,a),(a,a,a[1:]),(a,a,a.astype(int)),(a,a,a.ravel())):
            with self.assertRaises(ValueError):
                reconcile(*inputs)


if __name__=="__main__":
    unittest.main()
