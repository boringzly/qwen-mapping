import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
from PIL import Image
import torch

from scripts.aligned_predict import predict
from scripts.expert_predict import route
from scripts.map_data import paint


class AlignedInferenceTests(unittest.TestCase):
    def test_expert_threads_are_scoped(self):
        from scripts.aligned_predict import classify
        image = np.zeros((512,512,3),dtype=np.uint8)
        previous = torch.get_num_threads()
        with patch("scripts.aligned_predict._classify",side_effect=lambda _:torch.get_num_threads()):
            self.assertEqual(classify(image),8)
        self.assertEqual(torch.get_num_threads(),previous)
        with patch("scripts.aligned_predict._classify",side_effect=ValueError("missing")):
            with self.assertRaises(ValueError):
                classify(image)
        self.assertEqual(torch.get_num_threads(),previous)

    def test_routing(self):
        def check(text,task="segment",shape=(512,512)):
            return route(task,text,shape,"aligned")
        self.assertEqual(check("请勾出这张影像中的林地范围"),("aligned",2))
        self.assertEqual(check("提取水体"),("aligned",3))
        self.assertEqual(check("提取农田"),("aligned",1))
        self.assertEqual(check("检测道路",task="detect"),("boxes",None))
        self.assertEqual(check("提取道路变化",task="change"),("unsupported",None))
        self.assertEqual(check("提取水体",shape=(256,256)),("unsupported",None))
        for s in ["林地以外的区域","非耕地","除道路外的地区","提取道路和大棚","工厂"]:
            self.assertEqual(check(s),("unsupported",None))

    def test_separate_artifacts(self):
        with tempfile.TemporaryDirectory() as root, patch("scripts.aligned_predict.classify") as classify:
            path = Path(root)
            code = np.arange(11,dtype=np.uint8)[None]
            classify.return_value = code,"fixture"
            (path/"mask.png").write_bytes(b"original")
            info = predict(None,3,path)
            self.assertEqual((path/info["original"]).read_bytes(),b"original")
            self.assertEqual(info["foreground"],1)
            for k,want in (("selected",(code==3)*255),("class_ids",code),("color_map",paint(code))):
                with Image.open(path/info[k]) as image:
                    np.testing.assert_array_equal(np.asarray(image),want)


if __name__=="__main__":
    unittest.main()
