from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase

import numpy as np

from qwen_rs.change_filter import ARMS, candidate, examples, filter_masks, PIXEL_CAP
from scripts import change_screen as study


class ChangeScreenTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(1234)
        self.frames = list(rng.integers(0,256,(2,32,32,3),dtype=np.uint8))
        self.s = np.zeros((32,32),np.uint8)
        self.s[:18,:18] = 230
        self.s[18,18] = 128
        self.s[23,27] = 255
        self.s[23,28] = 127

    def test_symmetric_native_features(self):
        a = candidate(self.s,self.frames)
        b = candidate(self.s,self.frames[::-1])
        self.assertEqual(len(a.regions),2)
        self.assertEqual(len(a.ids),326)
        np.testing.assert_array_equal(a.regions,b.regions)
        np.testing.assert_array_equal(a.pixels,b.pixels)
        y = np.zeros_like(self.s)
        y[18,18] = 1
        e = examples(a,y,12)
        self.assertEqual(len(e["pixel"]),PIXEL_CAP)
        np.testing.assert_array_equal(e["region_y"],[1,0])
        self.assertAlmostEqual(e["weight"].sum(),326.)

    def test_subset(self):
        v = filter_masks(self.s,self.frames,lambda x:np.array([True,False]),lambda x:x[:,-15]>.8)
        self.assertEqual(tuple(v),ARMS)
        self.assertEqual([int(v[k].sum()) for k in ARMS],[326,325,325,324])
        empty = filter_masks(np.zeros_like(self.s),self.frames,None,None)
        self.assertFalse(any(x.any() for x in empty.values()))
        with self.assertRaises(ValueError):
            candidate(self.s[:10],self.frames)

    def test_training_guard(self):
        with self.assertRaises(ValueError):
            study.sample(0,dict(split="val"),{})

    def test_numeric_tree_roundtrip(self):
        rng = np.random.default_rng(62)
        a = rng.normal(size=(1500,8)).astype(np.float32)
        y = (a[:,1]>0).astype(np.uint8)
        params = study.fit(a,y,None)
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/"model.npz"
            study.save_arrays(f,params)
            model = study.Predictor(study.arrays(f))
            self.assertGreater(float(np.mean(model(a)==y)),.97)
            with self.assertRaises(ValueError):
                model(a[:,:4])

    def test_reject_invalid_subset(self):
        rows = [dict(images=["a","b"],size=[10,10])]
        item = dict(i=0,key=study.key(rows[0]),counts={k:[2,1,3,5,100] for k in ARMS})
        block = dict(inference="fixed",records=[item])
        study.verify(block,[0],rows,"fixed")
        item["counts"]["region"][1] += 1
        with self.assertRaises(ValueError):
            study.verify(block,[0],rows,"fixed")
