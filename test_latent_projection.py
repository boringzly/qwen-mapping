import unittest

import numpy as np

from qwen_rs.latent_projection import restrict
from scripts.map_data import PALETTE


class Projection(unittest.TestCase):
    def setUp(self):
        self.y=np.full((19,23),2,dtype=np.uint8)
        self.y[9,9]=10
        self.p=PALETTE[self.y]
        self.r=PALETTE[self.y].copy()

    def test_known_and_radius(self):
        self.p[9,13:15]=PALETTE[10]
        m,code,_,support,near=restrict(self.y,self.p,self.r,PALETTE)
        self.assertTrue(near.all())
        self.assertEqual(code[9,14],10)
        self.assertTrue(support[9,13])
        self.assertFalse(support[9,14])
        for k in ("supported","projected","strict"):
            self.assertEqual(m[k][9,13:15].tolist(),[10,2])
        self.assertTrue(np.array_equal(m["rotated_strict"],self.y))

    def test_out_of_palette(self):
        self.p[9,10]=[128,128,177]
        self.r[9,10]=[128,128,176]
        m,_,_,s,n=restrict(self.y,self.p,self.r,PALETTE)
        self.assertTrue(s[9,10])
        self.assertFalse(n[9,10])
        self.assertEqual([m[k][9,10] for k in ("supported","strict","rotated_strict")],[10,2,10])

    def test_projection_differs_from_fallback(self):
        self.p[9,10]=PALETTE[6]
        m,_,_,s,_=restrict(self.y,self.p,self.r,PALETTE)
        self.assertFalse(s[9,10])
        self.assertEqual(m["supported"][9,10],2)
        self.assertEqual(m["projected"][9,10],10)

    def test_no_wrap_or_invalid_classes(self):
        self.y[0,0]=6
        self.p[-1,0]=PALETTE[6]
        m,_,_,_,_=restrict(self.y,self.p,self.r,PALETTE)
        self.assertTrue(all(a[-1,0]==2 for a in m.values()))
        self.y[0,0]=255
        with self.assertRaises(ValueError):
            restrict(self.y,self.p,self.r,PALETTE)
