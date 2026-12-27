import unittest
import torch
from torch import nn

from qwen_rs.registered_reader import ARMS, SOURCES, build, codes, reader_loss, supervision
from scripts.land_detail import histogram


class TestRegisteredReader(unittest.TestCase):
    def test_alignment(self):
        y = torch.ones((1, 2, 512, 512), dtype=torch.uint8)
        y[:, 1] = 3
        y[:, :, 7, 7] = 255
        a, b = supervision(y, histogram)
        self.assertEqual(a.sum().item(), 256**2-16)
        self.assertTrue(torch.equal(a[:, 1], b[:, 3]))
        self.assertFalse(a[:, :, :4, :4].any())
        self.assertTrue(a[:, 1, 4, 4].item())

    def test_bad_labels(self):
        y = torch.zeros((1, 2, 512, 512), dtype=torch.uint8)
        for label in (11, 255):
            y[:, 1, 0, 0] = label
            with self.assertRaises(ValueError):
                supervision(y, histogram)

    def test_frozen(self):
        generators = {k: nn.Identity().eval() for k in SOURCES.values()}
        z = torch.ones(1, 32, 64, 64, requires_grad=True)
        for v in codes(z, z, generators).values():
            self.assertFalse(v.requires_grad)
            self.assertTrue(torch.all(v == 2))
        generators["map_center"].train()
        with self.assertRaises(ValueError):
            codes(z, z, generators)
        del generators["map_center"]
        with self.assertRaises(ValueError):
            codes(z, z, generators)

    def test_geometry_and_pairing(self):
        predicted = {k: torch.full((2, 1), float(v)) for k,v in
                     (("map_area", 2), ("map_center", 3), ("map_fine", 4))}
        clean = torch.tensor([[[6.], [7.]]]*2)
        def score(k):
            return reader_loss(k, nn.Identity(), predicted, clean, [10, 20],
                               lambda p,y: p.mean()+y).item()
        self.assertEqual(list(map(score, ARMS)), [12, 23, 24, 25])
        clean.fill_(0)
        self.assertEqual(list(map(score, ARMS)), [12, 23, 24, 21.5])
        with self.assertRaises(ValueError):
            score_with_grad = clean.requires_grad_()
            reader_loss("decode_center", nn.Identity(), predicted, score_with_grad, [10,20], None)

    def test_same_size(self):
        for name in ARMS:
            m = build(name)
            self.assertEqual(sum(v.numel() for v in m.parameters()), 29744)
            self.assertEqual(m(torch.randn(1, 32, 64, 64)).shape, (1, 11, 256, 256))
        with self.assertRaises(ValueError):
            build("other")
