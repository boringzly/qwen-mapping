import itertools
import unittest

import numpy as np

from qwen_rs.land_vote import decide
from qwen_rs.landcover import LABELS


class VoteTest(unittest.TestCase):
    def setUp(self):
        self.codes = np.array(list(itertools.product(range(4), repeat=3)), dtype=np.uint8)
        self.maps = {k: self.codes[:, i].reshape(8, 8) for i, k in enumerate(("vae", "qwen", "joint"))}
        self.z = np.resize(np.array([-1., 0., 1.]), (8, 8))
        self.sam = self.z < 0

    def run_mode(self, label=1, route="segment"):
        return decide("提取" + LABELS[label], route, self.z, self.sam, self.maps)

    def test_all_combinations(self):
        out, split = self.run_mode()
        swapped = dict(self.maps, vae=self.maps["qwen"], qwen=self.maps["vae"])
        alt, _ = decide(LABELS[1], "segment", self.z, self.sam, swapped)
        for k in ("vote", "ask", "ask_sam"):
            np.testing.assert_array_equal(alt[k], out[k])
        for i, (a, b, c) in enumerate(self.codes):
            majority = b if b in (a, c) else c
            tie = 0 < int((self.codes[i] == 1).sum()) < 3
            self.assertEqual(split.flat[i], tie)
            self.assertEqual(out["vote"].flat[i], majority == 1)
            self.assertEqual(out["ask"].flat[i], (self.z.flat[i] >= 0) if tie else c == 1)
            self.assertEqual(out["ask_sam"].flat[i], self.sam.flat[i] if tie else c == 1)
        self.assertFalse(np.any(out["vote"] & self.run_mode(2)[0]["vote"]))

    def test_non_segment_route(self):
        out, _ = self.run_mode(route="change")
        self.assertTrue(out["joint"].any())
        for k in ("base", "sam", "vote", "ask", "ask_sam"):
            self.assertFalse(out[k].any())

    def test_reject_unregistered_inputs(self):
        with self.assertRaises(ValueError):
            decide("提取道路和草地", "segment", self.z, self.sam, self.maps)
        with self.assertRaises(ValueError):
            decide("提取道路", "segment", self.z, self.sam[:-1], self.maps)
        self.maps["qwen"][1, 1] = 255
        with self.assertRaises(ValueError):
            self.run_mode()
