import unittest

import numpy as np

from scripts.change_recovery import profile


class RecoveryTest(unittest.TestCase):
    def test_intersections_and_thresholds(self):
        c = np.array([[0,0,4],[0,5,5],[1,8,1],[1,9,1],[5,3,2],[4,0,0]])
        result = profile(c,np.arange(6)<5)
        self.assertEqual(result,dict(n=5,blank=1,disjoint=1,hit=3,reached=2,half=1,fp=25,iou=7/45))

    def test_reject_background(self):
        with self.assertRaises(ValueError):
            profile(np.array([[0,5,0]]),np.array([True]))
