import unittest

import numpy as np

from qwen_rs.change_dispatch import choose, dispatch, POLICIES


class DispatchTest(unittest.TestCase):
    def test_thresholds(self):
        out = choose([0, 1, 10, 11, 5, 9], [2, 10, 11, 1, 0, 9],
                     [1, 0, 10, 1, 0, 9], [1000, 1000, 1000, 1000, 1000, 899])
        self.assertEqual(tuple(out), POLICIES)
        self.assertEqual(out["raw_agree"].tolist(), [0, 1, 0, 0, 0, 0])
        self.assertEqual(out["joint_agree"].tolist(), [0, 0, 2, 0, 0, 0])
        self.assertEqual(out["rescue"].tolist(), [2, 0, 0, 0, 0, 0])
        self.assertEqual(out["combined"].tolist(), [2, 1, 0, 0, 0, 0])
        self.assertEqual(out["veto"].tolist(), [0, 2, 0, 0, 2, 0])

    def test_replay_matches_masks(self):
        rng = np.random.default_rng(46)
        count = np.count_nonzero
        for _ in range(80):
            q, r = [rng.random((19, 29)) < rng.random() / 50 for _ in range(2)]
            j = r & (rng.random(q.shape) < .5)
            sizes = tuple(map(count, (q, r, j)))
            sel = choose(*sizes, q.size)
            for _ in range(2):
                y = rng.random(q.shape) < .25
                def record(m):
                    return count(y & m), count(~y & m), count(y & ~m)
                stats = [record(m) for m in (q, r, j)]
                self.assertEqual(sizes, tuple(t+f for t, f, _ in stats))
                for p in POLICIES:
                    result = dispatch(p, q, r, j)
                    self.assertEqual(record(result), stats[int(sel[p])])
                    self.assertFalse(np.shares_memory(result, (q, r, j)[int(sel[p])]))

    def test_invalid(self):
        for case in ((1, 1, 2, 100), (101, 0, 0, 100), (0, 0, 0, 0), (0., 0, 0, 1)):
            with self.assertRaises(ValueError):
                choose(*case)
        mask = np.eye(20, dtype=bool)
        with self.assertRaises(ValueError):
            dispatch("combined", mask, mask, ~mask)
        with self.assertRaises(ValueError):
            dispatch("rescue", mask, mask[:1], mask)
        with self.assertRaises(ValueError):
            dispatch("oracle", mask, mask, mask)
