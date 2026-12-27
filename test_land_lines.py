import unittest

import torch
import torch.nn.functional as F

from qwen_rs.land_lines import ARMS, LineDecoder, narrow_regions, objective, quadrant


class Lines(unittest.TestCase):
    def test_native_geometry_and_gradients(self):
        torch.manual_seed(12)
        x = torch.randn(2,3,32,32)
        z = torch.randn(2,11,16,16)
        for k in ARMS:
            model = LineDecoder(k)
            pred = model(z,x)
            torch.testing.assert_close(pred,F.interpolate(z,scale_factor=2,mode="bilinear",
                                                        align_corners=False),rtol=0,atol=0)
            y = torch.randint(11,(2,32,32))
            objective(pred,y,narrow_regions(y)).backward()
            self.assertGreater(model.head[1].weight.grad.abs().sum(),0)

    def test_native_detail(self):
        x = torch.zeros(1,3,24,24)
        x[:,:,::2,::2] = 1
        shifted = x.roll(1,-1)
        z = torch.zeros(1,11,12,12)
        m = LineDecoder("line_average").eval()
        torch.nn.init.normal_(m.head[1].weight)
        with torch.no_grad():
            self.assertTrue(torch.equal(m(z,x),m(z,shifted)))
            m.average = False
            self.assertFalse(torch.equal(m(z,x),m(z,shifted)))

    def test_no_missing_or_duplicate_supervision(self):
        grid = torch.arange(512*512).view(1,512,512)
        regions = [quadrant(quadrant(grid,i),i,True) for i in range(4)]
        for i,r in enumerate(regions):
            self.assertTrue(torch.equal(r,grid[:,(i//2)*256:(i//2+1)*256,(i%2)*256:(i%2+1)*256]))
        self.assertTrue(torch.equal(torch.cat(regions,1).flatten().sort().values,grid.flatten()))

    def test_real_halo_covers_receptive_field(self):
        torch.manual_seed(37)
        z,x = torch.randn(1,11,256,256),torch.randn(1,3,512,512)
        with torch.no_grad():
            for k in ARMS[:2]:
                m = LineDecoder(k).eval()
                torch.nn.init.normal_(m.head[1].weight,std=.05)
                full = m(z,x)
                for i in range(4):
                    part = m(quadrant(z,i),quadrant(x,i))
                    torch.testing.assert_close(quadrant(part,i,True),quadrant(quadrant(full,i),i,True),
                                               rtol=1e-5,atol=2e-6)

    def test_edges_and_ignored(self):
        y = torch.ones(1,32,32,dtype=torch.uint8)
        y[:,:,16] = 6
        thin,ring = narrow_regions(y)
        self.assertTrue(torch.equal(thin,y==6))
        self.assertEqual(ring.sum().item(),4*32)
        y[:,:,15] = 255
        thin,ring = narrow_regions(y)
        self.assertFalse(thin.any() or ring.any())
        y[:,:,:16] = 6
        self.assertFalse(narrow_regions(y)[0].any())

    def test_transpose(self):
        y = torch.randint(0,11,(2,24,36))
        for a,b in zip(narrow_regions(y),narrow_regions(y.transpose(1,2)),strict=True):
            self.assertTrue(torch.equal(a,b.transpose(1,2)))

    def test_no_support(self):
        logits = torch.randn(2,11,32,32,requires_grad=True)
        y = torch.full((2,32,32),255,dtype=torch.uint8)
        loss = objective(logits,y,narrow_regions(y))
        loss.backward()
        self.assertEqual(loss.item(),0.)
        self.assertEqual(logits.grad.abs().sum().item(),0.)

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            LineDecoder("none")
        with self.assertRaises(ValueError):
            LineDecoder("line_thin")(torch.rand(2,11,32,32),torch.rand(2,3,64,32))
        with self.assertRaises(ValueError):
            quadrant(torch.zeros(1,512,512),4)
        with self.assertRaises(ValueError):
            narrow_regions(torch.zeros(1,2,32))


if __name__=="__main__":
    unittest.main()
