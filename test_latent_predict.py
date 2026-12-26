import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts import latent_predict as expert
from scripts.expert_predict import experts,route
from scripts.map_data import paint


class LatentInference(TestCase):
    def test_route(self):
        for prompt,j in (("提取水体",3),("找到道路",6),("提取林地",2)):
            self.assertEqual(route("segment",prompt,(512,512),"latent-map"),("latent-map",j))
        for prompt in ("非道路","水体和道路","不含林地","去掉背景"):
            self.assertEqual(route("segment",prompt,(512,512),"latent-map"),("unsupported",None))
        self.assertEqual(route("segment","道路",(768,768),"latent-map"),("unsupported",None))
        self.assertEqual(route("change","道路",(512,512),"latent-map"),("unsupported",None))
        self.assertEqual(route("detect","道路",(512,512),"latent-map"),("boxes",None))

    def test_combine(self):
        y=np.full((13,13),6,np.uint8)
        y[1,1]=10
        code=np.full_like(y,10)
        near=np.ones(y.shape,bool)
        near[4,4]=False
        out=expert.combine(y,code,near)
        self.assertEqual(out[5,5],10)
        self.assertEqual(out[4,4],6)
        self.assertEqual(out[6,6],6)
        self.assertEqual(out[-1,-1],6)

    def test_files(self):
        semantic=np.zeros((512,512),np.uint8)
        semantic[5:13,5:9]=6
        code=semantic.copy()
        code[10:13]=4
        raw=paint(code)
        raw[5,5]=[245,245,245]
        with tempfile.TemporaryDirectory() as tmp,patch.object(expert,"generate",return_value=(semantic,raw)):
            path=Path(tmp)
            (path/"mask.png").write_bytes(b"unchanged")
            native=[torch.zeros((3,512,512),dtype=torch.uint8)]
            meta=experts(dict(task="segment"),dict(native=native),"提取道路",path,"latent-map")
            self.assertEqual(meta["foreground"],20)
            self.assertEqual((path/"mask.png").read_bytes(),b"unchanged")
            for k,x in (("raw",raw),("class_ids",code),("color_map",paint(code)),("selected",(code==6)*255),
                        ("semantic_classes",semantic),("semantic_colors",paint(semantic)),
                        ("semantic_mask",(semantic==6)*255),("joint_mask",(semantic==6)*255),
                        ("joint_classes",semantic),("joint_colors",paint(semantic))):
                with Image.open(path/meta[k]) as src:
                    np.testing.assert_array_equal(np.asarray(src),x)
            self.assertEqual(experts(dict(task="segment"),dict(native=native*2),"提取道路",path,
                                     "latent-map")["selected"],"mask.png")
