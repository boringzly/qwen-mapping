from unittest import TestCase

import numpy as np

from qwen_rs import map_alignment as align
from scripts.map_data import PALETTE
from scripts.map_flux import colors


def fixture(seed=42):
    rng = np.random.default_rng(seed)
    x = np.zeros((512,512),np.uint8)
    for _ in range(240):
        y,k = rng.integers(0,475,2)
        h,w = rng.integers(8,65,2)
        x[y:y+h,k:k+w] = rng.integers(1,11)
    return x


class AlignmentTests(TestCase):
    def test_directed_shift(self):
        ref = fixture()
        for dy,dx in ((0,0),(7,-12),(16,16),(-16,3),(-1,-5)):
            moved,valid = align.translate(ref,(dy,dx))
            self.assertEqual(align.register(ref,moved),(-dy,-dx))
            self.assertTrue(np.array_equal(ref[~valid],moved[~valid]))
            back,visible = align.translate(moved,(-dy,-dx))
            self.assertTrue(np.array_equal(back[visible],ref[visible]))

    def test_low_texture_and_spatial_negative(self):
        ref = fixture()
        plain = np.zeros_like(ref)
        self.assertEqual(align.register(plain,plain),(0,0))
        self.assertEqual(align.register(ref,plain),(0,0))
        half = align.translate(ref,(-8,7))[0]
        half[:256,256:] = ref[:256,256:]
        half[256:,:256] = ref[256:,:256]
        self.assertEqual(align.register(ref,half),(0,0))

    def test_legend(self):
        im = np.random.default_rng(5).integers(0,256,(150,128,3),dtype=np.uint8)
        for a,b in zip(align.nearest(im,PALETTE),colors(im),strict=True):
            np.testing.assert_array_equal(a,b)
        ref = fixture()
        rgb = PALETTE[ref]
        rgb[ref==5] = [245,10,20]
        palette = align.palette_correction(rgb,PALETTE,ref,ref>0)
        np.testing.assert_array_equal(palette[5],[245,10,20])
        same = align.palette_correction(rgb,PALETTE,ref,ref==0)
        np.testing.assert_array_equal(same,PALETTE)

    def test_reciprocal_and_collapsed(self):
        ref = fixture()
        lut = np.arange(11,dtype=np.uint8)
        lut[1],lut[2] = 2,1
        raw = PALETTE[lut[ref]]
        moved,_ = align.translate(raw,(6,-5))
        maps,stats = align.variants(ref,ref,ref,moved,PALETTE)
        self.assertEqual(stats["swaps"],1)
        self.assertEqual(stats["shift"],[-6,5])
        _,valid = align.translate(ref,(-6,5))
        np.testing.assert_array_equal(maps["semantic"][valid],ref[valid])
        np.testing.assert_array_equal(maps["corrected"],ref)
        collapsed = align.swaps(np.ones_like(ref),ref,ref>0)
        np.testing.assert_array_equal(collapsed,np.arange(11))

    def test_guarded_outputs(self):
        edge,joint = fixture(),fixture(12)
        rgb = PALETTE[fixture(4)]
        choices = np.where(np.indices(edge.shape)[0]>260,joint,edge)
        v,meta = align.variants(edge,joint,choices,rgb,PALETTE)
        self.assertEqual(meta["overlap"]+meta["outside"],edge.size)
        for k in ("shift_guard","corrected","rotated"):
            self.assertTrue(np.all((v[k]==choices)|(v[k]==edge)))
        with self.assertRaises(ValueError):
            align.variants(edge,joint,fixture(3),rgb,PALETTE)
