import unittest

import numpy as np

from qwen_rs.temporal_review import choices, select


class ReviewTest(unittest.TestCase):
    def test_small(self):
        sizes = np.array([0,1,4,3,5,3])
        r = choices(sizes,np.array([0,0,1,0,3,0]),np.array([0,0,2,2,6,3]),np.full(6,500))
        self.assertEqual(r["fusion"].tolist(), [0,1,1,1,1,1])
        np.testing.assert_array_equal(r["compact"],r["fusion"])
        self.assertEqual(r["review"].tolist(),[0,1,2,2,0,0])

    def test_large_ties(self):
        self.assertEqual(int(choices(2,5,3,100)["review"]),2)
        self.assertEqual(int(choices(2,3,3,100)["review"]),1)
        self.assertEqual(int(choices(1,0,1,100)["review"]),0)
        self.assertEqual(int(choices(1,0,1,99)["review"]),1)

    def test_exact_whole_masks(self):
        gen = np.random.default_rng(1227)
        for _ in range(24):
            masks = [gen.random((20,20)) < gen.random()*.03 for i in range(3)]
            for mode,indices in choices(*[a.sum() for a in masks],400).items():
                out,k = select(mode,*masks)
                self.assertEqual(k,int(indices))
                np.testing.assert_array_equal(out,masks[k])
                self.assertFalse(np.shares_memory(out,masks[k]))

    def test_invalid(self):
        for args in ((-1,0,0,1),(0,1,2,1),(0,0,0,0),(1.,0,0,1)):
            with self.assertRaises(ValueError):
                choices(*args)
        a = np.zeros((2,3),bool)
        with self.assertRaises(ValueError):
            select("compact",a,a,a.T)


if __name__ == "__main__":
    unittest.main()
