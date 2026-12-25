import unittest

import torch

from scripts.sam_support_audit import active_pixels


class SupportTest(unittest.TestCase):
    def test_class_specific_ignored_and_shared_positions(self):
        gold = torch.zeros(1,1,9,9)
        gold[...,3:5,3:5] = 1
        gold[...,2,3] = -1
        support = torch.ones_like(gold)
        support[...,4,4] = 0
        sample = dict(target=gold,paired_target=torch.zeros_like(gold),sam_agree=support)
        selected = active_pixels(sample)
        self.assertEqual([int(m.sum()) for m in selected],[34,0])
        self.assertFalse(selected[...,2,3].any())
        self.assertFalse(selected[...,4,4].any())
        sample["paired_target"] = (gold==0).float()
        self.assertTrue(active_pixels(sample).all(0).any())
        support.zero_()
        self.assertFalse(active_pixels(sample).any())


if __name__=="__main__":
    unittest.main()
