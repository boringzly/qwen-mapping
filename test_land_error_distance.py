import unittest

import numpy as np

from scripts.land_error_distance import measure, proximity, summary


def brute(g,p):
    out = np.zeros(9,np.int64)
    out[0] = (g&p).sum()
    for a,b,start in ((p,g,1),(g,p,5)):
        coords = np.argwhere(b)
        for pos in np.argwhere(a&~b):
            if not len(coords):
                out[start+3]+=1
            else:
                d = np.abs(coords-pos).max(1).min()
                out[start+(0 if d<=2 else 1 if d<=8 else 2)]+=1
    return out


class Distances(unittest.TestCase):
    def test_edges_no_wrap(self):
        a = np.zeros((17,17),bool)
        b = a.copy()
        a[0,0] = True
        for i in (0,1,2,3,8,9,16):
            b[i,i] = True
        self.assertEqual(measure(a,b,proximity(a)).tolist(),[1,2,2,2,0,0,0,0,0])
        self.assertEqual(measure(b,a,proximity(b)).tolist(),[1,0,0,0,0,2,2,2,0])

    def test_all_absent(self):
        a = np.zeros((17,17),bool)
        b = ~a
        self.assertEqual(measure(a,b,proximity(a))[4],a.size)
        self.assertEqual(measure(b,a,proximity(b))[8],b.size)
        self.assertEqual(measure(a,a,proximity(a)).sum(),0)
        self.assertEqual(summary(measure(b,a,proximity(b)))["oracle8"],0)

    def test_oracle(self):
        s = summary(np.array([10,1,2,3,4,4,3,2,1]))
        self.assertAlmostEqual(s["iou"],10/30)
        self.assertAlmostEqual(s["oracle2"],14/29)
        self.assertAlmostEqual(s["oracle8"],17/27)

    def test_grid_reference_and_ignored(self):
        rng = np.random.default_rng(112)
        for f in (.01,.05,.15):
            for _ in range(8):
                valid = rng.random((18,23))>.1
                g = valid&(rng.random(valid.shape)<f)
                p = valid&(rng.random(valid.shape)<f)
                actual = measure(g,p,proximity(g))
                np.testing.assert_array_equal(actual,brute(g,p))
                np.testing.assert_array_equal(actual,measure(g.T,p.T,proximity(g.T)))

    def test_mismatched(self):
        a = np.ones((8,9),bool)
        with self.assertRaises(ValueError):
            proximity(a.astype(np.uint8))
        with self.assertRaises(ValueError):
            measure(a,a.T,proximity(a))


if __name__=="__main__":
    unittest.main()
