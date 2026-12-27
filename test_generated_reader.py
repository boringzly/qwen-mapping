import unittest
import torch

from qwen_rs.generated_reader import ARMS, MapReader, exchange, training_input, valid_cells


class TestMapReader(unittest.TestCase):
    def test_neighbors(self):
        z = torch.zeros(1, 96, 3, 3)
        z[:, :, 0, 0] = 1
        shifted = exchange(z)
        self.assertEqual(int(shifted[0, :, 0, 0].sum()), 32)
        self.assertTrue((shifted[0, 32:40, 1, 1] == 1).all())
        self.assertEqual(shifted[0, :, -1, :].sum(), 0)
        self.assertEqual(shifted[0, :, :, -1].sum(), 0)
        self.assertEqual(int(shifted.sum()), 56)

    def test_same_state_and_locality(self):
        a, b = MapReader(False).eval(), MapReader(True).eval()
        b.load_state_dict(a.state_dict())
        x = torch.zeros(1, 32, 64, 64)
        x[:, :, 10, 12] = 1.
        with torch.no_grad():
            base = a(torch.zeros_like(x))
            left = a(x)-base
            right = b(x)-base
            self.assertEqual(left.shape, (1, 11, 256, 256))
            self.assertFalse(left[:, :, 36:40, 48:52].any())
            self.assertTrue(right[:, :, 36:40, 48:52].any())
            self.assertFalse(right[:, :, :36].any())

    def test_train_only_label(self):
        g, y = torch.zeros(1), torch.ones(1)
        for k in ARMS:
            self.assertIs(training_input(k, g, y), y if k == ARMS[0] else g)
        with self.assertRaises(ValueError):
            training_input(ARMS[1], g.requires_grad_(), y)

    def test_ignore_whole_cell(self):
        h = torch.zeros(1, 11, 256, 256)
        h[:, 1] = 1.
        h[:, 1, 5, 9] = .75
        v = valid_cells(h)
        self.assertEqual(v.sum(), 256*256-16)
        self.assertFalse(v[:, :, 4:8, 8:12].any())
        self.assertEqual(h[:, 1, 5, 9], .75)

    def test_invalid_shapes(self):
        x = torch.zeros(1, 32, 32, 32)
        for f in (exchange, MapReader(False), valid_cells):
            with self.assertRaises(ValueError):
                f(x)


if __name__ == "__main__":
    unittest.main()
