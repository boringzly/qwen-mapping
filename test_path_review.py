import unittest

import numpy as np

from scripts.path_review import select, DESIGN


class PathReview(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((17,17),np.uint8)
        self.base[4,4] = 6
        self.code = np.full_like(self.base,6)
        self.near = np.ones_like(self.base,bool)

    def test_local_and_corners(self):
        z = select(self.base,self.code,self.code,self.near,self.near)
        self.assertEqual(tuple(z),DESIGN)
        np.testing.assert_array_equal(z["near_hard"],self.code)
        for k in DESIGN[1:]:
            self.assertEqual(z[k][0,0],6)
            self.assertEqual(z[k][8,8],6)
            self.assertEqual(z[k][4,9],0)
            self.assertEqual(z[k][-1,-1],0)
            self.assertEqual(np.count_nonzero(z[k]),81)

    def test_independent_color_and_agreement(self):
        soft,sn,hn = self.code.copy(),self.near.copy(),self.near.copy()
        soft[0,0],sn[1,1],hn[2,2] = 1,False,False
        z = select(self.base,soft,self.code,sn,hn)
        self.assertEqual(z["agree_local"][3,3],6)
        for j in (0,1,2):
            self.assertEqual(z["agree_local"][j,j],0)
        self.assertEqual(z["local_soft"][2,2],6)
        self.assertEqual(z["local_hard"][1,1],6)
        self.assertEqual(z["local_soft"][0,0],0)

    def test_no_support_or_distant_color(self):
        far = ~self.near
        z = select(self.base,self.code,self.code,far,far)
        for x in z.values():
            np.testing.assert_array_equal(x,self.base)
        missing = np.full_like(self.code,10)
        w = select(self.base,missing,missing,self.near,self.near)
        np.testing.assert_array_equal(w["local_hard"],self.base)
        np.testing.assert_array_equal(w["near_hard"],missing)

    def test_invalid(self):
        for x in (self.base[:1],self.base.astype(float),self.code+10,self.code.astype(bool)):
            with self.assertRaises(ValueError):
                select(self.base,self.code,x,self.near,self.near)
        with self.assertRaises(ValueError):
            select(self.base,self.code,self.code,self.near,self.code)

    def test_no_new_positions_outside_hard_guard(self):
        rng = np.random.default_rng(137)
        x = [rng.integers(0,11,(512,512),dtype=np.uint8) for _ in range(3)]
        n = [rng.random((512,512))>.25 for _ in range(2)]
        z = select(*x,*n)
        dropped = z["agree_local"]!=x[0]
        self.assertTrue((z["agree_local"][dropped]==x[2][dropped]).all())
        self.assertFalse((dropped & ~(n[0]&n[1]&(x[1]==x[2]))).any())
        self.assertFalse((dropped & (z["local_hard"]==x[0])).any())
