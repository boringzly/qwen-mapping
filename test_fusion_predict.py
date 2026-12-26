from itertools import product
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from qwen_rs.land_vote import decide
from scripts.expert_predict import route
from scripts.fusion_predict import classify, predict, select
from scripts.map_data import LABELS, paint


class InferenceTests(TestCase):
    def test_pyramid(self):
        from scripts import pyramid_predict as p
        self.check_land_mode(p,"pyramid","edge")

    def test_support(self):
        from scripts import support_predict as p
        self.check_land_mode(p,"support","both")

    def check_land_mode(self,p,mode,decoder):
        from scripts.expert_predict import experts
        seq = np.arange(512*512,dtype=np.int32).reshape(512,512)
        code = (seq%11).astype(np.uint8)
        frames = dict(native=[torch.zeros(3,512,512,dtype=torch.uint8)])
        with patch.object(p,"classify",return_value=code),tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path/"mask.png").write_bytes(b"keep")
            r = experts(dict(task="segment"),frames,"提取道路",path,mode)
            self.assertEqual((r["label"],r["decoders"],r["decoder_checkpoint"]),(6,[decoder],p.WEIGHTS))
            self.assertEqual((r["route"],r["selected"]),(mode,f"mask-{mode}.png"))
            self.assertEqual((path/"mask.png").read_bytes(),b"keep")
            for k,v in (("selected",(code==6)*255),("class_ids",code),("color_map",paint(code))):
                with Image.open(path/r[k]) as img:
                    np.testing.assert_array_equal(np.asarray(img),v)
            both = dict(native=frames["native"]*2)
            r = experts(dict(task="segment"),both,"提取道路",path,mode)
            self.assertEqual(r["selected"],"mask.png")
        threads = torch.get_num_threads()
        with patch.object(p,"load_model",side_effect=ValueError("wrong hash")):
            with self.assertRaises(ValueError):
                p.classify(np.zeros((512,512,3),np.uint8))
        self.assertEqual(torch.get_num_threads(),threads)

    def test_only_supported_queries(self):
        for k in ("fusion","vote","pyramid","support"):
            self.assertEqual(route("segment","提取水体",(512,512),k),(k,3))
            self.assertEqual(route("detect","道路",(512,512),k),("boxes",None))
            for q,s,t in (("提取道路和大棚",512,"segment"),("工厂",512,"segment"),
                          ("除道路外",512,"segment"),("水域",256,"segment"),("林地",512,"change")):
                self.assertEqual(route(t,q,(s,s),k),("unsupported",None))

    def test_same_as_evaluation(self):
        ids = np.array(list(product(range(11),repeat=3)),dtype=np.uint8)
        maps = {k:ids[:,i,None] for i,k in enumerate(("vae","qwen","joint"))}
        code = select(maps,"vote")
        for i,label in enumerate(LABELS[1:],1):
            out,_ = decide(label,"segment",np.zeros_like(code),code>0,maps)
            np.testing.assert_array_equal(code==i,out["vote"])
        np.testing.assert_array_equal(select(maps,"fusion"),maps["joint"])

    def test_artifacts_and_fallback(self):
        x = np.arange(11,dtype=np.uint8)[None]
        maps = dict(qwen=x,vae=x,joint=10-x)
        with patch("scripts.fusion_predict.classify",return_value=maps), tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path/"mask.png").write_bytes(b"original")
            for mode,expected in (("vote",x),("fusion",10-x)):
                r = predict(None,2,path,mode)
                self.assertEqual((path/r["original"]).read_bytes(),b"original")
                for k,v in (("selected",(expected==2)*255),("class_ids",expected),("color_map",paint(expected))):
                    with Image.open(path/r[k]) as image:
                        np.testing.assert_array_equal(np.asarray(image),v)
                if mode=="vote":
                    self.assertEqual(r["disagreement_pixels"],10)
        threads = torch.get_num_threads()
        with patch("scripts.fusion_predict.load_models",side_effect=ValueError("missing")):
            with self.assertRaises(ValueError):
                classify(np.zeros((512,512,3),np.uint8),"fusion")
        self.assertEqual(torch.get_num_threads(),threads)
