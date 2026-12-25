from types import SimpleNamespace
import unittest
import numpy as np
import torch
from scripts.change_encoding import artifact, encode


class Dummy:
    def encode(self,x):
        z = x[:,:1,::8,::8].expand(-1,32,-1,-1)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda:z))


class EncodingTests(unittest.TestCase):
    def test_preserves_dates_and_scale(self):
        torch.set_num_threads(2)
        for n in (512,1024):
            a = np.zeros((n,n,3),np.uint8)
            z = encode(Dummy(),[a,a+255])
            self.assertEqual(z.shape,(2,32,n//8,n//8))
            self.assertTrue((z[0]==-1).all() and (z[1]==1).all())
        with self.assertRaises(ValueError):
            encode(Dummy(),[a,a[:512]])

    def test_training_only(self):
        row = dict(split="train",dataset="cd",task="change",images=["a","b"])
        other = dict(row,images=["b","a"])
        self.assertNotEqual(artifact(row),artifact(other))
        with self.assertRaises(ValueError):
            artifact(dict(row,split="val"))


if __name__=="__main__":
    unittest.main()
