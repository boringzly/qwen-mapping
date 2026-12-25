import unittest

import torch

from scripts.land_detail import LandDecoder, band, histogram, objective


class LandDetailTests(unittest.TestCase):
    def test_mixed_cells_and_nodata(self):
        y = torch.zeros(1,12,12,dtype=torch.uint8)
        y[0,:,5:] = 3
        h = histogram(y)
        self.assertEqual(h.shape,(1,11,6,6))
        self.assertEqual(h[0,3,0,2].item(),.5)
        self.assertTrue(band(h)[0,0,:,2].all())
        self.assertFalse(band(h)[0,0,:,5].any())
        y[0,1,6] = 255
        h = histogram(y)
        self.assertEqual(h[0,:,0,3].sum(),.75)
        self.assertFalse(band(h)[0,0,0,2])
        self.assertTrue(band(h)[0,0,2,2])

    def test_stride_and_loss(self):
        torch.set_num_threads(2)
        net = LandDecoder().to(memory_format=torch.channels_last)
        x = torch.randn(2,80,8,8).contiguous(memory_format=torch.channels_last)
        z = net(x)
        self.assertEqual(z.shape,(2,11,32,32))
        y = torch.randint(0,11,(2,64,64))
        h = histogram(y)
        a,b = objective(z,h,False),objective(z,h,True)
        self.assertGreater(b.item(),a.item())
        b.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        ignore = histogram(torch.full_like(y,255))
        self.assertEqual(objective(z,ignore,True).item(),0.)
        flat = histogram(torch.zeros_like(y))
        self.assertEqual(objective(z,flat,False).item(),objective(z,flat,True).item())


if __name__=="__main__":
    unittest.main()
