import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts import sam_land_predict as expert
from scripts.expert_predict import experts,route
from scripts.map_data import paint


class SamLandInference(TestCase):
    def test_single_class_route(self):
        def query(p,task="segment",side=512):
            return route(task,p,(side,side),"sam-land")
        self.assertEqual(query("提取水体"),("sam-land",3))
        self.assertEqual(query("提取道路"),("sam-land",6))
        for p in ("提取非道路","提取水域和林地","找出目标"):
            self.assertEqual(query(p),("unsupported",None))
        self.assertEqual(query("水域","change"),("unsupported",None))
        self.assertEqual(query("林地",side=1024),("unsupported",None))
        self.assertEqual(query("风机","detect"),("boxes",None))

    def test_files(self):
        code=np.zeros((512,512),dtype=np.uint8)
        code[1:8,1:12]=6
        code[14:30]=2
        with tempfile.TemporaryDirectory() as tmp, patch.object(expert,"classify",return_value=code):
            path=Path(tmp)
            original=path/"mask.png"
            original.write_bytes(b"unchanged")
            images=[torch.zeros((3,512,512),dtype=torch.uint8)]
            info=experts(dict(task="segment"),dict(native=images),"提取道路",path,"sam-land")
            self.assertEqual(info["foreground"],77)
            self.assertEqual(original.read_bytes(),b"unchanged")
            for k,expected in (("class_ids",code),("color_map",paint(code)),("selected",(code==6)*255)):
                with Image.open(path/info[k]) as src:
                    np.testing.assert_array_equal(np.asarray(src),expected)
            self.assertEqual(experts(dict(task="segment"),dict(native=images*2),"提取道路",path,
                                     "sam-land")["selected"],"mask.png")
