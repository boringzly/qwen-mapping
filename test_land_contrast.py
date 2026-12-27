import unittest

import torch
from torch.nn import functional as F

from qwen_rs.land_contrast import ARMS, loss, mass_weights, pair_loss
from qwen_rs.land_lines import narrow_regions, objective


class LandContrast(unittest.TestCase):
    def test_mass(self):
        y = torch.arange(256).reshape(1,16,16).remainder(11).byte()
        y[:,:,0] = 255
        a = torch.zeros_like(y,dtype=torch.bool)
        a[:,:3,:] = True
        b = (~a)&(y<7)
        w = mass_weights(y,(a,b))
        self.assertTrue((w[y==255]==0).all())
        self.assertGreater(w[a&(y==2)].mean(),w[b&(y==2)].mean())
        for k in range(11):
            torch.testing.assert_close(w[y==k].sum(),(y==k).sum().float())
        m = torch.randn(1,11,1,1).expand(1,11,16,16)
        torch.testing.assert_close(loss("line_mass",m,y,(a,b)),objective(m,y))

    def test_two_sides(self):
        y = torch.tensor([[[1,6,1,255]]],dtype=torch.uint8)
        z = F.one_hot(y.long().clamp_max(10),11).permute(0,3,1,2).float()
        t = y==6
        a = pair_loss(z,y,t)
        torch.testing.assert_close(a,F.softplus(torch.tensor(-2.)))
        self.assertLess(a,pair_loss(-z,y,t))
        self.assertEqual(pair_loss(z,y,~(y!=255)),0)
        torch.testing.assert_close(a,pair_loss(z.flip(3),y.flip(2),t.flip(2)))
        torch.testing.assert_close(a,pair_loss(z.transpose(2,3),y.transpose(1,2),t.transpose(1,2)))

    def test_no_class_bias(self):
        y = torch.randint(0,11,(2,17,19))
        thin,_ = narrow_regions(y)
        z = torch.randn(2,11,17,19,requires_grad=True)
        r = pair_loss(z,y,thin)
        torch.testing.assert_close(r,pair_loss(z+torch.randn(2,11,1,1),y,thin))
        r.backward()
        self.assertGreater(z.grad.abs().sum().item(),0.)
        self.assertLess(z.grad.sum((2,3)).abs().max().item(),1e-6)

    def test_absent_and_invalid(self):
        for k in ARMS:
            for v in (1,255):
                y = torch.full((2,12,12),v,dtype=torch.uint8)
                z = torch.randn(2,11,12,12,requires_grad=True)
                value = loss(k,z,y,narrow_regions(y))
                torch.testing.assert_close(value,objective(z,y))
                value.backward()
                self.assertTrue(z.grad.isfinite().all())
                if v==255:
                    self.assertEqual(z.grad.abs().sum().item(),0)
        with self.assertRaises(ValueError):
            loss("unknown",z,y,narrow_regions(y))
        with self.assertRaises(ValueError):
            mass_weights(y,(y==0,y))


if __name__=="__main__":
    unittest.main()
