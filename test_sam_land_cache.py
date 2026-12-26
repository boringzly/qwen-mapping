from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from scripts import sam_land_cache as c


def fake_model():
    # A horizontal ramp and a separate vertical ramp to detect axis or branch swaps.
    x = torch.arange(72,dtype=torch.bfloat16)[None,None,None,:].expand(1,256,72,72)
    state = dict(vision_features=x,interactive=dict(vision_features=x.transpose(2,3)))
    return SimpleNamespace(proc=SimpleNamespace(set_image=lambda _:dict(backbone_out=state)))


class CacheTests(TestCase):
    def setUp(self):
        self.before = torch.get_num_threads()
        torch.set_num_threads(c.THREADS)
        self.row = dict(images=["one.png"],split="train",task="segment",dataset="land-cover-v2",size=[512,512])
        self.im = np.zeros((512,512,3),np.uint8)

    def tearDown(self):
        torch.set_num_threads(self.before)

    def test_axes(self):
        f = c.encode(fake_model(),self.im)
        self.assertEqual(f.shape,c.SHAPE)
        self.assertEqual(f.dtype,np.float16)
        np.testing.assert_array_equal(f[0],f[-1].T)
        self.assertEqual(f[0,0,0],.0625)
        self.assertEqual(f[0,63,0],.0625)
        self.assertEqual(f[0,0,-1],70.9375)

    def test_refuse_validation(self):
        for replace in (dict(split="val"),dict(task="change"),dict(size=[1024,1024]),dict(dataset="aerial")):
            with self.assertRaises((RuntimeError,ValueError,AssertionError)):
                c.artifact(dict(self.row,**replace))

    def test_cache_digest_and_resume(self):
        with tempfile.TemporaryDirectory() as d,patch.object(c,"OUT",Path(d)), \
                patch.object(c,"DATA",Path(d)),patch.object(c,"guard"), \
                patch.object(c,"Sam31",return_value=fake_model()) as load:
            path = Path(d)/"one.png"
            c.Image.fromarray(self.im).save(path)
            c.worker([self.row],0,"abc")
            c.worker([self.row],0,"abc")
            load.assert_called_once()
            mark = c.parse(Path(d)/"worker0.json")[c.key(self.row)]
            np.testing.assert_array_equal(c.load(self.row,mark),c.encode(fake_model(),self.im))
            c.Image.fromarray(255-self.im).save(path)
            with self.assertRaises((RuntimeError,ValueError,AssertionError)):
                c.load(self.row,mark)
