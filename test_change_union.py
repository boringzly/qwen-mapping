from unittest import TestCase

import numpy as np

from qwen_rs.change_union import choices, select
from scripts.change_union_audit import union_counts


class VoteTests(TestCase):
    def test_sizes(self):
        a = choices([0,1,10,10,11,10,9],[1,0,10,9,9,11,10],[1000]*7)
        self.assertEqual(list(np.flatnonzero(a["union_agree"])),[2,3,6])
        self.assertEqual(list(np.flatnonzero(a["union_trim"])),[3])
        with self.assertRaises(ValueError):
            choices(1,2.0,100)
        with self.assertRaises(ValueError):
            choices([1],2,100)

    def test_exact_replay(self):
        rng = np.random.default_rng(1226)
        for _ in range(30):
            q = rng.random((40,50)) < .009
            raw = rng.random(q.shape) < .012
            a,b = (raw & (rng.random(raw.shape)<.5) for _ in range(2))
            for y in (q,raw,a,b,~a,~b):
                def counts(x):
                    return np.array([[(x&y).sum(),(x&~y).sum(),(~x&y).sum(),y.sum(),y.size]])
                u = union_counts(*map(counts,(raw,a,b,a&b)))
                np.testing.assert_array_equal(u,counts(a|b))
                for name,take in choices(counts(q)[0,:2].sum(),u[0,:2].sum(),y.size).items():
                    chosen = select(name,q,a,b)
                    np.testing.assert_array_equal(counts(chosen),u if take else counts(q))
                    if name=="union_trim":
                        self.assertLessEqual(chosen.sum(),q.sum())

    def test_invalid_overlap(self):
        raw = np.array([[1,2,3,4,8]])
        empty = np.array([[0,0,4,4,8]])
        for args in [(raw,raw,raw,empty),(raw,empty,raw,raw),(raw,raw,empty,empty+1)]:
            with self.assertRaises(ValueError):
                union_counts(*args)
        with self.assertRaises(ValueError):
            select("union_agree",np.zeros((2,3),bool),np.zeros((3,2),bool),np.zeros((2,3),bool))
