from unittest import TestCase

import numpy as np
import torch

from scripts.change_screen_precision import quantize,check_precision


class PrecisionTests(TestCase):
    def test_near_zero_and_signed_zero(self):
        z = torch.tensor([-5.,-1.1920928955078125e-7,-8.940696716308594e-8,-1e-12,
                          -0.,0.,1e-12,1.1920928955078125e-7,5.],dtype=torch.float32)
        score,n = quantize(z)
        self.assertEqual(n,int(((z<0)&(z.sigmoid()==.5)).sum()))
        self.assertGreaterEqual(n,1)
        np.testing.assert_array_equal(score>=128,z.numpy()>=0)
        self.assertEqual(score[3:7].tolist(),[127,128,128,128])

    def test_identity_everywhere_else(self):
        z = torch.cat((torch.linspace(-10,10,200003),torch.linspace(-1e-5,1e-5,200003)))
        base = (z.sigmoid()*255).round().byte().numpy()
        score,n = quantize(z)
        ok = (base>=128)==(z.numpy()>=0)
        np.testing.assert_array_equal(score[ok],base[ok])
        self.assertEqual(n,int((~ok).sum()))
        self.assertTrue((score[~ok]==127).all())

    def test_wrong_input(self):
        for z in (torch.tensor([float("nan")]),torch.tensor([float("inf")]),torch.ones(4).half()):
            with self.assertRaises(ValueError):
                quantize(z)

    def test_provenance(self):
        rec = dict(counts=dict(raw=[1,2,3,4,5]))
        data = dict(records=[rec])
        self.assertEqual(check_precision(data,"fixed"),(0,0))
        rec["ties"] = 1
        with self.assertRaises(ValueError):
            check_precision(data,"fixed")
        data["precision"]="fixed"
        self.assertEqual(check_precision(data,"fixed"),(1,1))
        with self.assertRaises(ValueError):
            check_precision(data,"wrong")
