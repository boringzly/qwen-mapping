from unittest import TestCase

import numpy as np

from scripts.vision_routes import contrasts, route


class VisionReplay(TestCase):
    def test_pairing(self):
        self.assertEqual(contrasts("vision"),{"p_vision":"adapt","q_vision":"adapt_query"})
        self.assertEqual(contrasts("visual_kd")["q_visual_kd"],"q_both")
        self.assertEqual(contrasts("visual_all")["p_visual_all"],"p_all")

    def test_selection_with_and_without_positives(self):
        def counts(pred,truth):
            t = np.minimum(truth,pred)
            return np.stack([t,pred-t,truth-t,np.full_like(t,truth),np.full_like(t,10000)],1)
        for truth in (0,1000):
            q,j,m = [counts(np.array(a),truth) for a in
                     ([0,100,99,101,500],[8,110,50,125,130],[0,20,25,110,150])]
            z,r = route(q,j,m)
            self.assertEqual(r,[2,2,1])
            np.testing.assert_array_equal(z,np.stack([q[0],q[1],j[2],m[3],j[4]]))

    def test_mismatched_area(self):
        x = np.zeros((1,5),np.int64)
        y = x.copy()
        y[0,4] = 9000
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            route(x,y,y)
