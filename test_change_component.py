from unittest import TestCase

import numpy as np

from scripts.change_component import pixel_weights


class ComponentTests(TestCase):
    def test_relative_influence_and_mass(self):
        a = np.log1p(np.array([16,256,16,256,1024**2],np.float32))
        y = np.array([0,0,1,1,1])
        w = np.array([2.,2.,1.,1.,3.])
        for exponent,ratio in [(0,1),(.5,4),(1,16)]:
            weights = pixel_weights(a,y,w,exponent)
            for i in (0,1):
                self.assertAlmostEqual(w[y==i].sum(),weights[y==i].sum())
                self.assertAlmostEqual(weights[2*i]/weights[2*i+1],ratio)
        np.testing.assert_array_equal(pixel_weights(a,y,w,0),w)

    def test_reject_bad_weights(self):
        a = np.log1p([100,256])
        for args in [(a,[1,1],[1,1],1.),(a,[0,1],[np.nan,1],1.),(a,[0,1],[0,1],1.),
                     (a,[1,0],[1,1],-1.),([0,1],[1,0],[1,1],1.),(a,[1],[1,1],1.)]:
            with self.assertRaises(ValueError):
                pixel_weights(*args)
