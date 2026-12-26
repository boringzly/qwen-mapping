import unittest

import numpy as np

from qwen_rs.change_agreement import POLICIES,select,use_expert


class AgreementTests(unittest.TestCase):
    def test_endpoints_and_tie(self):
        out=use_expert([0,1,10,10,11,9],[1,0,10,9,1,10],[1000]*6)
        self.assertEqual(tuple(out),POLICIES)
        for k,want in zip(POLICIES,([1],[3],[1,3],[1,3,4]),strict=True):
            self.assertEqual(list(np.flatnonzero(out[k])),want)

    def test_replay_with_different_labels(self):
        rng=np.random.default_rng(5)
        for _ in range(30):
            a,b=(rng.random((30,40))<rng.random()/60 for _ in range(2))
            for target in (a,b,~a,~b):
                def counts(mask):
                    return np.array([(target&mask).sum(),(~target&mask).sum(),(target&~mask).sum()])
                rows=np.stack([counts(a),counts(b)])
                sizes=rows[:,:2].sum(1)
                for policy,value in use_expert(*sizes,a.size).items():
                    mask=select(policy,a,b)
                    np.testing.assert_array_equal(rows[int(value)],counts(mask))
                    self.assertLessEqual(mask.sum(),a.sum())

    def test_geometry(self):
        with self.assertRaises(ValueError):
            use_expert([1],2,12)
        with self.assertRaises(ValueError):
            use_expert(50,7,48)
        with self.assertRaises(ValueError):
            select("both",np.zeros((4,4),bool),np.zeros((4,5),bool))
