import unittest
import torch

from qwen_rs.land_presence import ARMS, Presence, corrections, present
from scripts.land_presence import omissions


class TestPresence(unittest.TestCase):
    def test_presence(self):
        y = torch.tensor([[[1, 1, 255], [10, 0, 6]], [[255, 0, 0], [0, 0, 0]]], dtype=torch.uint8)
        expected = torch.zeros(2, 10)
        expected[0, [0, 5, 9]] = 1.
        torch.testing.assert_close(present(y), expected)

    def test_bad_labels(self):
        for code in (11, 128, 255):
            with self.assertRaises(ValueError):
                present(torch.full((2, 3, 4), code, dtype=torch.uint8))

    def test_no_evidence(self):
        counts = torch.arange(1, 11)
        bias = corrections(torch.logit(counts[None].float() / 11), counts, 11)
        self.assertEqual(tuple(bias), ARMS)
        for m in bias.values():
            self.assertEqual(m.shape, (1, 11, 1, 1))
            self.assertFalse(m.any())

    def test_direction(self):
        x = torch.zeros(3, 10)
        x[0], x[1] = -1000., 1000.
        down, up, both = corrections(x, torch.arange(1, 11), 11).values()
        self.assertTrue((down <= 0).all() and (up >= 0).all())
        self.assertTrue((both[0, 1:] == -1).all() and (both[1, 1:] == 1).all())
        self.assertTrue(both[2, 1] > 0 and both[2, 10] < 0)
        self.assertFalse(both[:, 0].any())
        torch.testing.assert_close(down + up, both)

    def test_bad_prior(self):
        for count in (0, 11):
            with self.assertRaises(ValueError):
                corrections(torch.zeros(1, 10), torch.full((10,), count), 11)
        with self.assertRaises(ValueError):
            corrections(torch.full((1, 10), float("nan")), torch.ones(10), 11)

    def test_all_features(self):
        head = Presence()
        tensors = [torch.randn(1, c, w, w, requires_grad=True) for c, w in ((2048, 32), (512, 64), (32, 64))]
        out = head(*tensors)
        self.assertEqual(out.shape, (1, 10))
        out.mean().backward()
        self.assertTrue(all(t.grad.abs().sum() > 0 for t in tensors))
        with self.assertRaises(ValueError):
            head(*reversed(tensors))

    def test_omissions(self):
        import numpy as np
        truth = np.array([[1, 1, 2, 0, 255]])
        pred = np.array([[2, 0, 0, 3, 1]])
        self.assertEqual(omissions(pred, truth, 1), (1, 2, 0, 0))
        self.assertEqual(omissions(pred, truth, 2), (0, 0, 0, 0))
        self.assertEqual(omissions(pred, truth, 3), (0, 0, 1, 1))
        self.assertEqual(omissions(pred, truth, 4), (0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
