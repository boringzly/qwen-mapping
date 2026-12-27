import unittest
import torch
from torch.nn import functional as F

from qwen_rs.land_contrast import loss as parent
from qwen_rs.land_lines import narrow_regions, quadrant
from qwen_rs.land_overlap import ARMS, RADIUS, loss, neighborhood, overlap, supervision


class LandOverlap(unittest.TestCase):
    def test_dilation_and_no_wrap(self):
        y = torch.zeros((2, 19, 32), dtype=torch.uint8)
        y[0, 0, 0] = 1
        y[0, 13, 10] = 255
        y[1, 18, 31] = 7
        y[1, 2, 11] = 10
        gold = torch.stack([y == i for i in range(1, 8)], 1)
        expected = F.max_pool2d(gold.float(), 17, 1, 8).bool()
        torch.testing.assert_close(neighborhood(y), expected)
        self.assertEqual(int(expected.sum()), 162)
        self.assertFalse(neighborhood(y)[:, 1:6].any())

    def test_cross_quadrant_halo(self):
        y = torch.zeros((1, 512, 512), dtype=torch.uint8)
        y[:, 254:257, 252:259] = 6
        y[:, 256:, 263] = 7
        y[:, :15, 254] = 255
        full = neighborhood(y)
        for j in range(4):
            local = quadrant(neighborhood(quadrant(y, j)), j, True)
            oy, ox = (j//2)*256, (j%2)*256
            torch.testing.assert_close(local, full[:, :, oy:oy+256, ox:ox+256])

    def test_equal_negative_mass(self):
        y = torch.zeros((2, 30, 31), dtype=torch.uint8)
        y[0, 0, 0] = 6
        y[1, 1:4, 1:5] = 1
        y[1, 10, :] = 255
        pos, neg, weight = supervision(y, neighborhood(y))
        self.assertFalse((pos & neg).any())
        self.assertFalse(weight[1, :, 10].any())
        self.assertEqual(float(weight[0, 5, 0, 0]), 0.)
        self.assertEqual(weight[0, 5, 0, RADIUS+1], weight[0, 5, 0, RADIUS]*2)
        self.assertEqual(weight[0, 5, 0, RADIUS+1], weight[1, 5, 0, 0])
        torch.testing.assert_close(weight.sum((0,2,3)), neg.float().sum((0,2,3)))

    def test_soft_iou_limit(self):
        y = torch.tensor([[[1, 1, 6, 6, 255]]], dtype=torch.uint8)
        pred = torch.tensor([[[1, 6, 6, 0, 1]]])
        z = F.one_hot(pred, 11).permute(0, 3, 1, 2).float() * 100
        pos, neg, reweighted = supervision(y, neighborhood(y))
        # One matched out of two for class 1 and one out of three for class 6.
        expected = torch.tensor(1 - (.5 + 1/3) / 2)
        torch.testing.assert_close(overlap(z, pos, neg), expected)
        torch.testing.assert_close(overlap(z, pos, reweighted), expected)

    def test_gradient_on_distant_confusion(self):
        y = torch.zeros((1, 20, 20), dtype=torch.uint8)
        y[0, 0, 0] = 3
        y[0, -1, -1] = 255
        logits = torch.zeros(1, 11, 20, 20, requires_grad=True)
        pos, neg, weight = supervision(y, neighborhood(y))
        plain = overlap(logits, pos, neg)
        far = overlap(logits, pos, weight)
        torch.testing.assert_close(plain, far)
        far.backward()
        g = logits.grad[0, 3]
        self.assertLess(g[0, 0], 0)
        self.assertGreater(g[1, 1], 0)
        torch.testing.assert_close(g[15, 15], 2*g[1, 1])
        self.assertFalse(logits.grad[:, :, -1, -1].any())

    def test_missing_primary_classes(self):
        for i in (255, 0, 9):
            y = torch.full((1, 10, 10), i, dtype=torch.uint8)
            z = torch.randn(1, 11, 10, 10, requires_grad=True)
            regions = narrow_regions(y)
            masks = supervision(y, neighborhood(y))
            for k in ARMS:
                v = loss(k, z, y, regions, masks)
                torch.testing.assert_close(v, parent("line_pair", z, y, regions))
                v.backward()
                self.assertTrue(torch.isfinite(z.grad).all())

    def test_corrupt_labels(self):
        y = torch.ones((1, 12, 15), dtype=torch.uint8)
        with self.assertRaises(ValueError):
            neighborhood(y*11)
        with self.assertRaises(ValueError):
            supervision(y, neighborhood(y*2))
        with self.assertRaises(ValueError):
            supervision(y, neighborhood(y)[:, :, 1:])
        with self.assertRaises(ValueError):
            loss("other", None, y, None, None)


if __name__ == "__main__":
    unittest.main()
