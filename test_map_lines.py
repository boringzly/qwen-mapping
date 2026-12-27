import unittest

import numpy as np

from qwen_rs.map_lines import preserve, supports


class MapLineTest(unittest.TestCase):
    def test_thin_without_widening(self):
        x = np.ones((24,31),np.uint8)
        x[:,12:14] = 6
        narrow,linked = supports(x)
        np.testing.assert_array_equal(narrow,x==6)
        np.testing.assert_array_equal(linked[1:-1],narrow[1:-1])
        self.assertFalse(linked[[0,-1]].any())
        out = preserve(x,np.ones_like(x),linked)
        np.testing.assert_array_equal(out[1:-1],x[1:-1])
        self.assertEqual(out.dtype,np.uint8)

    def test_single_speckle(self):
        a = np.ones((17,17),np.uint8)
        a[8,8] = 7
        narrow,linked = supports(a)
        self.assertEqual(narrow.sum(),1)
        self.assertFalse(linked.any())
        a[8,8] = 0
        self.assertFalse(supports(a)[0].any())

    def test_rotation(self):
        x = np.ones((25,25),np.uint8)
        np.fill_diagonal(x,3)
        a,b = supports(x)
        self.assertTrue(b[12,12])
        self.assertTrue(np.all(~b|a))
        for i in (1,2,3):
            c,d = supports(np.rot90(x,i))
            np.testing.assert_array_equal(c,np.rot90(a,i))
            np.testing.assert_array_equal(d,np.rot90(b,i))

    def test_no_padding_wrap(self):
        a = np.ones((12,12),np.uint8)
        a[:,:2] = 5
        self.assertFalse(supports(a)[0].any())
        a[:,:6] = 5
        self.assertFalse(supports(a)[0].any())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            supports(np.ones((12,12),np.uint8)*255)
        with self.assertRaises(ValueError):
            preserve(np.zeros((20,20),np.uint8),np.zeros((20,19),np.uint8),np.ones((20,20),bool))
