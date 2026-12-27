import unittest
import torch
from qwen_rs.land_paths import ARMS, LandPaths, SpatialFilter


class TestLandPaths(unittest.TestCase):
    def test_support(self):
        for cross in (False,True):
            m = SpatialFilter(2,cross)
            m.weight.data.fill_(1.)
            x = torch.zeros(1,2,17,17)
            x[0,0,8,8] = 1
            z = m(x)
            y,r = torch.meshgrid(torch.arange(-8,9),torch.arange(-8,9),indexing="ij")
            expect = ((y*r==0)&(y.abs()+r.abs()<=6) if cross else
                      (y.abs()<=2)&(r.abs()<=2))
            torch.testing.assert_close(z[0,0],expect.float())
            self.assertEqual(float(z.detach().sum()),25)
            z.sum().backward()
            self.assertTrue((m.weight.grad[0]==1).all())

    def test_center_and_no_wrap(self):
        x = torch.randn(1,3,16,16)
        for cross in (False,True):
            m = SpatialFilter(3,cross)
            m.weight.data.zero_()
            m.weight.data[:,12] = 1
            torch.testing.assert_close(m(x),x)
            m.weight.data.fill_(1.)
            a = torch.zeros_like(x)
            a[:,:,0,0] = 1
            self.assertFalse(m(a)[:,:,-1].any())
            self.assertFalse(m(a)[:,:,:,-1].any())

    def test_modalities(self):
        args = [torch.randn(1,c,n,n,requires_grad=True) for c,n in
                ((3,512),(32,64),(2048,32),(512,64))]
        left,right = [LandPaths(a) for a in ARMS]
        right.load_state_dict(left.state_dict())
        self.assertEqual(sum(p.numel() for p in left.parameters()),sum(p.numel() for p in right.parameters()))
        first = left(*args)
        other = right(*args)
        self.assertEqual(first.shape,(1,11,256,256))
        self.assertFalse(torch.equal(first,other))
        other.square().mean().backward()
        for a in args:
            self.assertTrue(torch.isfinite(a.grad).all() and a.grad.abs().sum()>0)
        with self.assertRaises(ValueError):
            left(args[0],args[1],args[3],args[2])

    def test_unknown(self):
        with self.assertRaises(ValueError):
            LandPaths("wrong")
