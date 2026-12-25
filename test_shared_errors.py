import unittest
import numpy as np
from scripts import balance, cascade, query
from scripts.shared_errors import cohort, persistent, spatial


class SharedErrors(unittest.TestCase):
    def test_cohorts(self):
        groups = [cohort(x) for x in (balance,cascade,query)]
        self.assertEqual([len(g) for g in groups], [23,27,31])
        self.assertTrue(groups[0].keys() < groups[1].keys() < groups[2].keys())
        self.assertIn("atlas-v1/semantic",groups[2])
        self.assertIn("query-v1/semantic",groups[2])

    def test_matching_area_and_integer_thresholds(self):
        counts = np.array([[[0,0,1],[0,0,1]], [[0,1,1],[0,0,1]], [[0,0,4],[1,0,3]],
                           [[1,0,9],[0,0,10]], [[2,0,18],[10,0,10]],
                           [[0,10,0],[0,11,0]], [[0,1,0],[0,0,0]]])
        result = persistent(counts,np.array([1,1,4,10,20,0,0]),np.full(7,1000))
        self.assertEqual(result["small"], dict(n=4, missed=2, no_output=1, below_10=2,
                                               below_25=3, below_50=4))
        self.assertEqual(result["tiny"]["n"],2)
        self.assertEqual(result["large"]["below_50"],0)
        self.assertEqual(result["empty"],dict(n=2,any_response=1,over_or_at_1pct=1))

    def test_group_denominator(self):
        a = {"1":{"x":[0,3,0]},"2":{"x":[0,1,4]},"3":{"x":[1,0,0]}}
        b = {"1":{"x":[0,1,0]},"2":{"x":[1,0,3]},"3":{"x":[0,1,1]}}
        result = spatial({"a":a,"b":b},["x"])["x"]
        self.assertEqual(result,dict(positive_groups=2,below_25=0,below_50=1,truth_share_below_25=0.))
        b["2"]["x"] = [1,1,3]
        self.assertEqual(spatial({"a":a,"b":b},["x"])["x"]["truth_share_below_25"],.8)
