import unittest
import numpy as np
from qwen_rs.change_geometry import measure


class Geometry(unittest.TestCase):
    def setUp(self):
        self.y=np.zeros((64,64),bool)
        self.y[1:4,1:4]=True
        self.a=self.y.copy()
        self.b=np.zeros_like(self.a)

    def test_blank(self):
        self.assertEqual(measure(self.a,self.b,self.y),dict(group="blank",gap=None,shared=0,area=9))

    def test_corner_connected(self):
        self.a[4,4]=self.b[4,4]=True
        self.assertEqual(measure(self.a,self.b,self.y),dict(group="partial",gap=1,shared=1,area=10))

    def test_shared_false_object_does_not_count(self):
        self.a[12,5]=self.b[12,5]=True
        self.assertEqual(measure(self.a,self.b,self.y),dict(group="separate",gap=9,shared=0,area=9))

    def test_multiple_true_regions(self):
        self.y[53,53]=self.a[53,53]=True
        self.b[55,55]=True
        self.assertEqual(measure(self.a,self.b,self.y),dict(group="separate",gap=2,shared=0,area=10))

    def test_invalid(self):
        for args in ((self.a,self.a,self.y),(self.b,self.b,self.y),(self.a,self.b[:1],self.y),
                     (self.a,self.b,self.y.astype(np.uint8))):
            with self.assertRaises(ValueError):
                measure(*args)
