import unittest

import numpy as np

from scripts.visual_kd_gallery import strata


class TestVisualCases(unittest.TestCase):
    def test_split_at_half_and_one_percent(self):
        # A perfect half at the 1% boundary counts as a successful small change.
        a = [0, 0, 2, 2, 200]
        b = [1, 0, 1, 2, 200]
        c = [0, 1, 2, 2, 200]
        q = np.array([a, b, b, [0, 1, 0, 0, 200], [0, 0, 3, 3, 200]])
        z = np.array([b, a, c, [0, 0, 0, 0, 200], [3, 0, 0, 3, 200]])
        groups = strata(q, z)
        self.assertEqual({k:np.flatnonzero(v).tolist() for k,v in groups.items()},
                         dict(recovered=[0], cleared=[1], displaced=[2], half_gain=[0], half_loss=[1, 2],
                              empty_fixed=[3]))

    def test_bad_pair(self):
        a = np.array([[0, 4, 0, 0, 3]])
        with self.assertRaises(ValueError):
            strata(a, a)
        with self.assertRaises(ValueError):
            strata(a, a + 1)


if __name__ == "__main__":
    unittest.main()
