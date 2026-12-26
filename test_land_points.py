import unittest

import numpy as np
import torch
from torch.nn import functional as F

from qwen_rs import land_points as points


class PointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(6)
        self.image=torch.rand(1,3,24,32)
        self.z=torch.randn(1,11,12,16)
        self.grids=points.grids(self.z,self.image)

    def test_no_initial_change_or_grid_offset(self):
        nets={k:points.PointHead(k) for k in points.MODES}
        reference=F.interpolate(self.z,(24,32),mode="bilinear",align_corners=False)[0]
        for img in points.classify(nets,self.grids,chunk=23).values():
            np.testing.assert_array_equal(img,reference.argmax(0))
        ids=torch.tensor([[0,31,32,353,767]])
        values=points.features(self.grids,ids)
        for j,i in enumerate(ids[0]):
            torch.testing.assert_close(values[0,j,:11],reference[:,i//32,i%32])
            torch.testing.assert_close(values[0,j,22:25],self.image[0,:,i//32,i%32])
        with self.assertRaises(ValueError):
            points.grids(self.z,self.image[:,:,:-1])

    def test_control_and_ignore(self):
        f=points.features(self.grids,torch.arange(80)[None])
        a=points.PointHead("context_only")
        b=points.PointHead("native_rgb")
        torch.nn.init.normal_(a.net[-1].weight)
        b.load_state_dict(a.state_dict())
        changed=f.clone()
        changed[:,:,22:]+=1
        torch.testing.assert_close(a(f),a(changed))
        self.assertFalse(torch.equal(b(f),b(changed)))
        target=torch.randint(0,11,(1,80),dtype=torch.uint8)
        target[:,::2]=255
        y=b(f)
        grad,=torch.autograd.grad(points.objective(y,target),y)
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum()>0)
        self.assertFalse(grad[:,::2].any())
        self.assertEqual(float(points.objective(y.detach(),torch.full_like(target,255))),0.)

    def test_fixed_point_selection(self):
        z=torch.zeros(2,11,24,32)
        z[:,0,:,:16]=9.
        def select():
            return points.sample_indices(z,torch.Generator().manual_seed(37),128)
        u,h=select()
        self.assertEqual(u.shape,(2,128))
        self.assertTrue(torch.equal(u[:,:64],h[:,:64]))
        self.assertTrue(((h[:,64:]%32)>=16).all())
        self.assertTrue(torch.equal(h,select()[1]))
        with self.assertRaises(ValueError):
            points.sample_indices(z,torch.Generator(),7)
