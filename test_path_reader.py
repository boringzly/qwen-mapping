import unittest

import torch

from qwen_rs.path_reader import ARMS, build, logits


class TestPathReader(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(138)
        self.x = dict(cls=torch.randn(1,11,256,256),initial=torch.randn(1,32,64,64),
                      generated=torch.randn(1,32,64,64))

    def test_zero_correction(self):
        for arm in ARMS:
            h = build(arm)
            y = logits(arm,h,self.x)
            expected = torch.zeros_like(y) if arm=="map_only" else self.x["cls"]
            self.assertTrue(torch.equal(y,expected))
            (y.square().mean() if arm!="map_only" else y.mean()).backward()
            self.assertTrue(h.head[-2].weight.grad.abs().max().item()>0)

    def test_frozen_input_routing(self):
        h = build(ARMS[0]).eval()
        with torch.no_grad():
            h.head[-2].weight.normal_(0,.1)
            y = {k:logits(k,h,self.x) for k in ARMS}
            torch.testing.assert_close(y["map_skip"],y["map_only"]+self.x["cls"])
            self.assertFalse(torch.equal(y["map_skip"],y["prior_skip"]))
            x = dict(self.x,generated=self.x["initial"])
            self.assertTrue(torch.equal(y["prior_skip"],logits("map_skip",h,x)))

    def test_invalid(self):
        h = build("map_only")
        with self.assertRaises(ValueError):
            build("unknown")
        for name in self.x:
            with self.assertRaises(ValueError):
                logits("map_only",h,{**self.x,name:self.x[name][...,:8]})
            with self.assertRaises(ValueError):
                logits("map_only",h,{**self.x,name:self.x[name].clone().requires_grad_(True)})
