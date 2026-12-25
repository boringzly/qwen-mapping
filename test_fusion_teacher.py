from unittest import TestCase

import numpy as np
import torch

from scripts.fusion_teacher import accepted,probabilities,verify_map


class DataTests(TestCase):
    def test_thresholds_and_gradients(self):
        y = torch.tensor([[[[-1.,1.,1.,0.,0.,0.]]]])
        p = torch.tensor([[[[255,140,141,114,115,0]]]],dtype=torch.uint8)
        sample = dict(target=y,paired_target=y,expert_prob=torch.cat([p,p]))
        _,yes,no = accepted(sample,True)
        self.assertEqual(yes[0].flatten().tolist(),[False,False,True,False,False,False])
        self.assertEqual(no[1].flatten().tolist(),[False,False,False,True,False,True])

    def test_probabilities(self):
        z = torch.zeros(1,11,128,128)
        z[:,6] = 10
        a = probabilities(z)[0]
        verify_map(a)
        self.assertTrue((np.argmax(a,0)==6).all())
        with self.assertRaises(ValueError):
            verify_map(a.astype(np.float32))
        with self.assertRaises(ValueError):
            verify_map(np.zeros_like(a))
        z[0,0,0,0] = torch.nan
        with self.assertRaises(ValueError):
            probabilities(z)
