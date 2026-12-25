from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from scripts import flux_draft as exp


class FluxDraftTests(TestCase):
    def test_boundaries_colors_and_distant_claims(self):
        edge = np.ones((16,16),np.uint8)
        edge[:,:4] = 7
        joint = np.full_like(edge,7)
        raw = exp.paint(joint)
        raw[0,4] = [110,128,179]
        raw[1,4] = exp.paint(np.array([[2]],np.uint8))[0,0]
        maps,close = exp.variants(edge,joint,raw)
        self.assertFalse(close[0,4])
        self.assertEqual(maps["guarded"][0,4],1)
        self.assertEqual(maps["guarded"][1,4],1)
        self.assertEqual(maps["guarded"][2,7],7)
        self.assertEqual(maps["guarded"][2,8],1)
        self.assertTrue((maps["local"][:,:8]==7).all())
        self.assertTrue((maps["local"][:,8:]==1).all())
        self.assertEqual(maps["raw"][1,4],2)

    def test_unaltered_draft(self):
        x = np.random.default_rng(42).integers(0,11,(80,80),dtype=np.uint8)
        maps,close = exp.variants(x,np.flipud(x),exp.paint(x))
        self.assertTrue(close.all())
        for name in ("edge","raw","guarded"):
            np.testing.assert_array_equal(maps[name],x)

    def test_sealing(self):
        with tempfile.TemporaryDirectory() as d,patch.object(exp,"OUT",Path(d)):
            p = Path(d)/"a.png"
            exp.save_png(p,np.zeros((512,512,3),np.uint8))
            exp.write(Path(d)/"a.json",dict(plan="x",sha=exp.checksum(p),tile="a"))
            self.assertEqual(exp.verify_raw("a","x").shape,(512,512,3))
            with self.assertRaises((RuntimeError,ValueError,AssertionError)):
                exp.verify_raw("a","other")
            p.write_bytes(b"corrupt")
            with self.assertRaises((RuntimeError,ValueError,AssertionError)):
                exp.verify_raw("a","x")

    def test_count_prompts_but_do_not_repeat_areas(self):
        items = {str(i):[] for i in range(178)}
        for i in range(200):
            items[str(i%178)].append((i,dict(foreground=i//20+1,instruction=str(i),mask="shared")))
        y = np.tile(np.arange(64,dtype=np.uint8)%10+1,(64,1))
        y[0] = 255
        draft = np.where(y==255,0,y).astype(np.uint8)
        rgb = exp.paint(y)
        before = torch.get_num_threads()
        try:
            with tempfile.TemporaryDirectory() as d,patch.object(exp,"OUT",Path(d)), \
                    patch.object(exp,"verify_raw",return_value=rgb),patch.object(exp,"guard"), \
                    patch.object(exp,"rgb",return_value=[rgb]),patch.object(exp,"target",return_value=y):
                for tile in items:
                    exp.write(Path(d)/(tile+".json"),{})
                exp.write(Path(d)/"index.json",{t:exp.checksum(Path(d)/(t+".json")) for t in items})
                report,gallery = exp.score(items,lambda _:{"edge":draft},lambda _:{"joint":draft},"test")
                self.assertEqual(len(gallery),10)
                self.assertEqual(report["rows"]["edge"]["seven"],[1.,1.])
                self.assertEqual(report["rows"]["raw"]["geometry"]["valid"],178*63*64)
                self.assertEqual(report["rows"]["guarded"]["edits"]["changed"],0)
        finally:
            torch.set_num_threads(before)
