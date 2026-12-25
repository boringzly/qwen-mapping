import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.change_vision import artifact, check, encode


class TemporalGridTest(unittest.TestCase):
    def test_guarded_pair(self):
        row = dict(images=["first","second"],size=[1024,1024],split="train",task="change",dataset="cd")
        self.assertNotEqual(artifact(row),artifact(dict(row,images=row["images"][::-1])))
        for override in (dict(split="val"),dict(task="segment"),dict(size=[512,1024]),dict(images=["first"])):
            with self.assertRaises(ValueError):
                artifact(dict(row,**override))

    @patch("scripts.change_vision.pixels.features")
    def test_order(self,features):
        def fake(_,x):
            self.assertEqual(x.shape,(1,1,3,512,512))
            return x[0,:,0,::16,::16].unsqueeze(1).expand(-1,2048,-1,-1)
        features.side_effect = fake
        image = np.zeros((512,512,3),np.uint8)
        image[:16,:16,0] = 255
        pair = [image,255-image]
        z = encode(None,pair)
        self.assertEqual(z[0,1,0,0],1.)
        self.assertEqual(z[0,0,0,1],-1.)
        np.testing.assert_array_equal(z[::-1],encode(None,pair[::-1]))
        z[0,0,0,0] = np.nan
        with self.assertRaises(ValueError):
            check(z,512)
        with self.assertRaises(ValueError):
            check(z[:1],512)
        with self.assertRaises(ValueError):
            encode(None,[image,image[:256]])
