import unittest
import torch
from qwen_rs.region_presence import ARMS, RegionalPresence, adjust, targets


class RegionalStudy(unittest.TestCase):
    def test_valid_zeros_are_negative(self):
        y = torch.zeros(1, 512, 512, dtype=torch.uint8)
        y[:, :128, :128] = 255
        y[0, 127, 128] = 10
        y[0, 128, 127] = 3
        y[0, 511, 511] = 9
        labels, valid = targets(y)
        self.assertEqual(int(valid.sum()), 15)
        self.assertFalse(valid[0, 0, 0])
        self.assertEqual(labels.nonzero().tolist(), [[0,0,1,9],[0,1,0,2],[0,3,3,8]])

    def test_bad_codes(self):
        for c in (11, 254, 255):
            with self.assertRaises(ValueError):
                targets(torch.full((1, 512, 512), c, dtype=torch.uint8))

    def test_invalid_input_grid(self):
        with self.assertRaises(ValueError):
            RegionalPresence()(torch.zeros(1, 2048, 1, 1), None, None)

    def test_grid_and_gradients(self):
        torch.manual_seed(9)
        m = RegionalPresence()
        z = m(torch.randn(1,2048,32,32), torch.randn(1,512,64,64), torch.randn(1,32,64,64))
        self.assertEqual(tuple(z.shape), (1,4,4,10))
        z.sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
        self.assertEqual(sum(p.numel() for p in m.parameters()), 167306)

    def test_symmetric_mixture(self):
        scores = torch.zeros(1,11,512,512)
        local = torch.zeros(1,4,4,10)
        local[0,0,3,1] = 10.
        local[0,3,0,1] = -10.
        bias = torch.zeros(1,11,1,1)
        bias[0,6] = .8
        res = adjust(scores, bias, local, torch.tensor([8]*10), 16)
        self.assertEqual(tuple(res), ARMS)
        g, r, both = res.values()
        self.assertTrue(torch.all(g[:,6] == .8))
        self.assertTrue(torch.all(r[:,6] == 0))
        self.assertTrue(torch.all(both[:,0] == 0))
        self.assertEqual(float(r[0,2,0,0]), 0.)
        self.assertLess(float(r[0,2,-1,0]), -.99)
        self.assertGreater(float(r[0,2,0,-1]), .99)
        torch.testing.assert_close((g+r)*.5, both, rtol=0, atol=0)
        self.assertFalse(scores.any())

    def test_bad_prior(self):
        with self.assertRaises(ValueError):
            adjust(torch.zeros(1,11,512,512), torch.zeros(1,11,1,1), torch.zeros(1,4,4,10),
                   torch.tensor([16]*10), 16)


if __name__ == "__main__":
    unittest.main()
