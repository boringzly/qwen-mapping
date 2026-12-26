import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts import code_predict as expert
from scripts.expert_predict import experts, route
from scripts.map_data import paint


class BoundaryInference(TestCase):
    def test_route(self):
        for prompt,label in (("提取水体",3),("提取道路",6),("提取大棚",7)):
            self.assertEqual(route("segment",prompt,(512,512),"latent-boundary"),("latent-boundary",label))
        for prompt in ("非道路","水体和道路","林地以外","不含草地"):
            self.assertEqual(route("segment",prompt,(512,512),"latent-boundary"),("unsupported",None))
        self.assertEqual(route("change","道路",(512,512),"latent-boundary"),("unsupported",None))
        self.assertEqual(route("segment","道路",(768,768),"latent-boundary"),("unsupported",None))
        self.assertEqual(route("detect","道路",(512,512),"latent-boundary"),("boxes",None))

    def test_sam_support(self):
        for mode in ("sam-flux","sam-flux-centered"):
            self.assertEqual(route("segment","提取道路",(512,512),mode),(mode,6))
            self.assertEqual(route("segment","非道路",(512,512),mode),("unsupported",None))
            self.assertEqual(route("segment","水体与耕地",(512,512),mode),("unsupported",None))
            self.assertEqual(route("change","提取道路",(512,512),mode),("unsupported",None))
            self.assertEqual(route("detect","提取道路",(512,512),mode),("boxes",None))
            self.assertEqual(route("segment","提取道路",(1024,1024),mode),("unsupported",None))

    def test_checked_output(self):
        ground = np.zeros((512,512),np.uint8)
        ground[2:10,2:10] = 6
        raw = ground.copy()
        raw[9:13,9:13] = 6
        raw[42,42] = 6
        checked = raw.copy()
        checked[42,42] = 0
        with tempfile.TemporaryDirectory() as tmp, patch.object(expert,"generate",return_value=(ground,paint(raw))):
            path = Path(tmp)
            (path/"mask.png").write_bytes(b"original")
            native = [torch.zeros((3,512,512),dtype=torch.uint8)]
            report = experts(dict(task="segment"),dict(native=native),"提取道路",path,"latent-boundary")
            self.assertEqual(report["selected"],report["joint_mask"])
            self.assertEqual(report["foreground"],int((checked==6).sum()))
            self.assertEqual((path/"mask.png").read_bytes(),b"original")
            for k,data in (("class_ids",checked),("generated_classes",raw),("semantic_classes",ground),
                           ("selected",(checked==6)*255),("generated_mask",(raw==6)*255),("raw",paint(raw))):
                with Image.open(path/report[k]) as im:
                    np.testing.assert_array_equal(np.asarray(im),data)
            self.assertEqual(experts(dict(task="segment"),dict(native=native*2),"提取道路",
                                     path,"latent-boundary")["selected"],"mask.png")
