import unittest
import numpy as np

from qwen_rs.change_regimes import partition, REGIMES


class TestRegimes(unittest.TestCase):
    def test_threshold_and_native_sizes(self):
        n = np.array([512**2,1024**2,10000,10000,10000])
        z = partition([2621,10486,200,100,101],[2620,10485,101,100,100],n)
        self.assertEqual(tuple(z), REGIMES)
        np.testing.assert_array_equal(z["both_small"], [1,0,0,1,0])
        np.testing.assert_array_equal(z["crossing"], [0,1,0,0,1])
        np.testing.assert_array_equal(z["both_large"], [0,0,1,0,0])
        np.testing.assert_array_equal(z["proposal_small"], [1,1,0,1,1])

    def test_invalid(self):
        for a,b,n in [([2],[3],[4]),([10],[0],[11]),([1],[1],[0]),([2],[1.5],[2]),
                      ([1],[1,1],[1]),([2],[1],[1]),(1,1,2),([],[],[])]:
            with self.assertRaises(ValueError):
                partition(a,b,n)

    def test_exact_decomposition(self):
        rng = np.random.default_rng(136)
        n = rng.choice([512**2,1024**2], size=600)
        a = rng.integers(1,n//20)
        c = rng.integers(1,a+1)
        z = partition(a,c,n)
        np.testing.assert_array_equal(z["both_small"] | z["crossing"], z["proposal_small"])
        np.testing.assert_array_equal(sum(z[k].astype(int) for k in REGIMES[:3]),np.ones_like(n))
