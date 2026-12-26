import unittest

import torch
from torch.nn import functional as F

from qwen_rs.palette_guidance import condition, GUIDES


class PaletteTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(201)
        self.guides = dict(original=torch.randn(1,11,256,256),centered=torch.randn(1,11,256,256))
        self.anchors = torch.randn(11,32)
        self.z = torch.randn(1,32,64,64)
        self.vision = torch.randn_like(self.z)

    def get(self,k):
        return condition(k,self.guides,self.anchors,self.z,self.vision)

    def test_raw_reference_and_local_grid(self):
        for k,(src,temp) in GUIDES.items():
            base,patch = self.get(k)
            p = (self.guides[src]/temp).softmax(1)
            torch.testing.assert_close(F.pixel_shuffle(patch[:,:176],4),p,rtol=0,atol=0)
            torch.testing.assert_close(patch[:,176:208],self.z/3)
            torch.testing.assert_close(patch[:,208:],self.vision)
            # A single chosen cell checks the palette average at the same location.
            mean = p[0,:,20:24,36:40].mean((1,2))
            torch.testing.assert_close(base[0,:,5,9],mean@self.anchors)

    def test_fixed_source_and_sharpening(self):
        for a,b in (("code_boundary","original_sharp"),("center_soft","center_sharp")):
            x,y = (self.get(k)[1][:,:176] for k in (a,b))
            u,v = F.pixel_shuffle(x,4),F.pixel_shuffle(y,4)
            self.assertTrue(torch.equal(u.argmax(1),v.argmax(1)))
            torch.testing.assert_close(v,u.square()/u.square().sum(1,keepdim=True))
        expected = self.get("center_sharp")
        self.guides["original"].fill_(float("nan"))
        torch.testing.assert_close(self.get("center_sharp"),expected)

    def test_wrong_grid(self):
        self.guides["centered"] = self.guides["centered"][:,:,:-1]
        with self.assertRaises(ValueError):
            self.get("center_soft")
