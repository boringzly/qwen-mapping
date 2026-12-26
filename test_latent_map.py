from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from qwen_rs.latent_map import LatentMap,map_loss
from scripts import flux_label_cache as cache


class LatentMapTests(TestCase):
    def test_palette_and_alignment(self):
        lut = torch.arange(11*32).view(11,32).float()
        net = LatentMap(nn.Identity(),lut)
        x = torch.full((1,11,8,12),-200.)
        blocks = torch.tensor([[2,4,6],[1,3,5]])
        for i in range(2):
            for j in range(3):
                x[0,blocks[i,j],4*i:4*i+4,4*j:4*j+4] = 0
        z = torch.zeros(1,32,2,3)
        p,d = net.synthesize(x,z,z)
        self.assertTrue(torch.equal(p[0].permute(1,2,0),lut[blocks]))
        self.assertFalse(d.any())
        with self.assertRaises(ValueError):
            net(x,z,z)
        with self.assertRaises(ValueError):
            LatentMap(nn.Identity(),lut[:9])

    def test_loss_masks_full_cells_and_backpropagates(self):
        y = torch.ones(1,16,24,dtype=torch.uint8)
        y[0,4,5] = 255
        z = torch.zeros(1,32,2,3,requires_grad=True)
        goal = torch.ones_like(z)
        loss = map_loss(z,goal,y)
        self.assertAlmostEqual(float(loss.detach()),.5)
        loss.backward()
        self.assertFalse(z.grad[:,:,0,0].any())
        self.assertEqual(int((z.grad!=0).sum()),32*5)
        self.assertEqual(float(map_loss(z.detach(),goal,y.fill_(255))),0)
        with self.assertRaises(ValueError):
            map_loss(z,goal,y[:,:,:16])

    def test_only_training_labels(self):
        with patch.object(cache,"target",side_effect=AssertionError) as read:
            for split in ("test","val"):
                with self.assertRaises(ValueError):
                    cache.label(dict(split=split,dataset="land-cover-v2",task="segment"))
            read.assert_not_called()
        with patch.object(cache,"target",return_value=np.zeros((3,4),np.uint8)):
            _,sha = cache.label(dict(split="train",dataset="land-cover-v2",task="segment"))
            self.assertEqual(len(sha),64)
