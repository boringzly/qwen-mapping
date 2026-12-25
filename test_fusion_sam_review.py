from unittest import TestCase

import numpy as np

from scripts.fusion_sam_review import budget, counts


class CoverageTest(TestCase):
    def test_unreachable_and_invalid(self):
        p = np.zeros((15,15),bool)
        p[:,:7] = True
        g = p.copy()
        g[0,[0,6,7,14]] = ~g[0,[0,6,7,14]]
        valid = np.ones_like(g)
        valid[1,0] = False
        g[1,0] = False
        c = budget(counts(p,g,valid,1))
        self.assertEqual((c["fp"],c["fn"],c["can_remove"],c["can_recover"]),(2,2,1,1))
        self.assertEqual(c["ceiling"],103/105)
        self.assertEqual(budget(counts(p,g,valid,7))["ceiling"],103/104)
        self.assertEqual(budget(counts(p,g,valid,8))["ceiling"],1.)

    def test_absent_and_whole_image(self):
        g = np.eye(10,dtype=bool)
        valid = np.ones_like(g)
        self.assertEqual(budget(counts(~valid,g,valid,16))["ceiling"],0.)
        self.assertEqual(budget(counts(valid,g,valid,16))["ceiling"],.1)
