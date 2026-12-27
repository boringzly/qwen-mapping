import unittest

import torch
from torch.nn import functional as F

from qwen_rs.palette_guidance import condition
from qwen_rs.path_palette import conditions


class PathPalette(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(131)
        self.s = torch.randn(1, 11, 256, 256)
        self.a = torch.randn(11, 32)
        self.z = torch.randn(1, 32, 64, 64)
        self.v = torch.randn_like(self.z)

    def get(self):
        return conditions(self.s, self.a, self.z, self.v)

    def test_reference_and_shared_features(self):
        r = self.get()
        prior = condition("center_sharp", {"centered": self.s}, self.a, self.z, self.v)
        torch.testing.assert_close(r["path_soft"], prior, atol=0, rtol=0)
        self.assertIs(r["path_hard"][1], r["path_soft"][1])
        self.assertFalse(torch.equal(r["path_soft"][0], r["path_hard"][0]))
        torch.testing.assert_close(F.pixel_shuffle(r["path_hard"][1][:,:176], 4), (2*self.s).softmax(1))

    def test_top_class_per_subcell_not_per_block(self):
        self.s.fill_(0)
        self.s[:,10,8:11,20:24] = 1
        self.s[:,6,11,20:24] = 1
        a = self.get()["path_hard"][0][0]
        torch.testing.assert_close(a[:,2,5], .75*self.a[10] + .25*self.a[6])
        torch.testing.assert_close(a[:,2,4], self.a[0])
        torch.testing.assert_close(a[:,5,2], self.a[0])

    def test_order_preserving_transform(self):
        a = self.get()
        self.s.mul_(.2)
        b = self.get()
        torch.testing.assert_close(a["path_hard"][0], b["path_hard"][0], atol=0, rtol=0)
        self.assertFalse(torch.equal(a["path_soft"][0], b["path_soft"][0]))

    def test_invalid_inputs(self):
        self.s[0,1,2,3] = float("nan")
        with self.assertRaises(ValueError):
            self.get()
        self.s = self.s.nan_to_num()[:,:,:-1]
        with self.assertRaises(ValueError):
            self.get()
