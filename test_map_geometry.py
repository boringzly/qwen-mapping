import unittest

import numpy as np

from qwen_rs.diagnostics import scores
from scripts.map_geometry import measure, OFFSETS


class MapGeometry(unittest.TestCase):
    def test_swapping_names_preserves_geometry(self):
        y = np.zeros((120,112),np.uint8)
        y[:,56:] = 1
        a,r = measure(1-y,y,np.ones_like(y,dtype=bool))
        self.assertEqual(a['close_wrong'],y.size)
        self.assertEqual(a['interior'],(120-16)*(112-16-18))
        self.assertEqual(a['interior_wrong'],a['interior'])
        self.assertEqual(scores(r[0])['boundary_f1'],1.)
        self.assertEqual(scores(r[OFFSETS.index((0,16))])['boundary_f1'],0.)

    def test_known_displacement_and_invalid_mask(self):
        y = np.zeros((128,128),np.uint8)
        y[64:] = 1
        y[:,:10] = 255
        p = np.zeros_like(y)
        p[68:] = 1
        stats,grid = measure(p,y)
        self.assertEqual(stats["wrong"],118*4)
        self.assertEqual(stats["interior_wrong"],0)
        self.assertEqual(scores(grid[0])["boundary_f1"],0.)
        self.assertEqual(scores(grid[OFFSETS.index((-4,0))])["boundary_f1"],1.)
        with self.assertRaises(ValueError):
            measure(y,p)
