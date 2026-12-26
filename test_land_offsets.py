import unittest

import numpy as np

from qwen_rs.land_offsets import move_labels,measure,fields
from scripts.land_offsets import scan


class LandOffsets(unittest.TestCase):
    def setUp(self):
        self.y=np.random.default_rng(271).integers(0,11,(32,32),dtype=np.uint8).repeat(16,0).repeat(16,1)

    def test_orientation(self):
        for d in ((-7,4),(2,-11),(17,0)):
            shifted=move_labels(self.y,d)
            image=np.random.default_rng(43).integers(0,255,(256,3),dtype=np.uint8)[shifted]
            x=measure(image,self.y)
            self.assertTrue(x["accepted"])
            self.assertEqual(x["offset"],list(d))
            self.assertEqual(x["first"],x["second"])

    def test_margins(self):
        y=move_labels(self.y,(-7,4))
        self.assertTrue((y[-7:]==255).all() and (y[:,:4]==255).all())
        self.assertTrue(np.array_equal(y[:-7,4:],self.y[7:,:-4]))
        self.assertTrue(np.array_equal(move_labels(self.y,(0,0)),self.y))

    def test_flat_and_registered(self):
        image=np.random.default_rng(43).integers(0,255,(256,3),dtype=np.uint8)[self.y]
        self.assertFalse(measure(image,self.y)["accepted"])
        self.assertFalse(measure(image*0,self.y)["accepted"])
        y=np.zeros_like(self.y)
        y[::3]=255
        self.assertFalse(measure(image,y)["eligible"])

    def test_independent_search(self):
        image=np.random.default_rng(43).integers(0,255,(512,512,3),dtype=np.uint8)
        a,_=fields(image,self.y)
        image[:256,:256]=0
        b,_=fields(image,self.y)
        self.assertTrue(np.array_equal(a[1],b[1]))
        self.assertFalse(np.array_equal(a[0],b[0]))

    def test_reject_val(self):
        with self.assertRaises(Exception):
            scan({"split":"val"})
        with self.assertRaises(ValueError):
            move_labels(self.y,(128,1))
