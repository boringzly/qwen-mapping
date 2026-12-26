from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from qwen_rs.auto_experts import LAND, TEMPORAL, decide
from qwen_rs.landcover import LABELS
from scripts.expert_predict import experts, route


class ExpertRoutingTests(TestCase):
    def test_land(self):
        for label,name in enumerate(LABELS[1:],1):
            for text in (f"请勾出这张影像中的{name}范围",f"把属于{name}的像素标出来。",f"提取{name}"):
                self.assertEqual(decide("segment",text,[(512,512)])[:2],(LAND,label))
        for text,label in [("请帮我提取水体！",3),("标出图中所有温室",7),("分割农田",1)]:
            self.assertEqual(route("segment",text,(512,512),"auto"),(LAND,label))

    def test_conservative(self):
        for text in ("提取非水体","水体和公路","识别居民地中的屋顶","哪些是林地以外的区域",
                     "标出大棚的边界","检测道路变化","勾出耕地和水域","提取水体面积大于一亩的部分"):
            self.assertEqual(decide("segment",text,[(512,512)])[0],"unsupported")
        for shapes in ([],[(512,512)]*2,[(512,768)],[(1024,1024)]):
            self.assertEqual(decide("segment","提取水体",shapes)[0],"unsupported")
        for text in ("提取未变化区域","两期影像中哪些地方没有变化？","提取耕地变化","提取新建建筑"):
            self.assertEqual(decide("change",text,[(512,512)]*2)[0],"unsupported")

    def test_change(self):
        for text in ("检测两期影像的变化区域","两期影像中哪些位置发生了变化？","请标出变化","提取变化掩膜"):
            for size in (512,1024):
                self.assertEqual(decide("change",text,[(size,size)]*2)[0],TEMPORAL)
        for shapes in ([(512,512)],[(512,512),(1024,1024)],[(512,512)]*3,[(768,768)]*2):
            self.assertEqual(decide("change","检测变化",shapes)[0],"unsupported")

    def test_skip_and_boxes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = torch.zeros(3,512,512,dtype=torch.uint8)
            result = experts({"task":"detect"},{},"检测风机",root,"auto")
            self.assertEqual(result["selected"],"boxes")
            for task,text,n in [("segment","非水体",1),("change","检测变化",1),("segment","提取道路",2)]:
                result = experts({"task":task},{"native":[image]*n},text,root,"auto")
                self.assertEqual((result["selected"],result["route"]),("mask.png","unsupported"))
            self.assertEqual(list(root.iterdir()),[])

    def test_segment_dispatch(self):
        with patch("scripts.code_predict.predict",return_value=dict(route=LAND,selected="checked.png")) as fn:
            image = torch.zeros(3,512,512,dtype=torch.uint8)
            result = experts({"task":"segment"},{"native":[image]},"提取道路",None,"auto")
            self.assertEqual(result["selected"],"checked.png")
            self.assertEqual(result["original"],"mask.png")
            self.assertEqual(fn.call_args.args[1:],(6,None,LAND))

    def test_binary_policy(self):
        with TemporaryDirectory() as tmp,patch("scripts.temporal_predict.load_model"),patch(
                "scripts.temporal_predict.proposal",return_value=np.zeros((512,512),bool)):
            root = Path(tmp)
            image = torch.zeros(3,512,512,dtype=torch.uint8)
            for n,select in [(0,False),(2621,True),(2622,False)]:
                mask = np.zeros((512,512),np.uint8)
                mask.flat[:n] = 255
                Image.fromarray(mask).save(root/"mask.png")
                result = experts({"task":"change"},{"native":[image,image]},"提取变化区域",root,"auto")
                self.assertEqual(result["route"],TEMPORAL)
                self.assertEqual(result["selected"],"mask-temporal.png" if select else "mask.png")
                np.testing.assert_array_equal(np.asarray(Image.open(root/"mask.png")),mask)
