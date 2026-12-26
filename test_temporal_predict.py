from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from scripts.expert_predict import experts, route
from scripts import temporal_predict as review


class TemporalReviewTests(TestCase):
    def test_only_change(self):
        for task,size,name in (("detect",512,"boxes"),("segment",512,"unsupported"),
                               ("change",512,"temporal"),("change",1024,"temporal"),
                               ("change",768,"unsupported")):
            self.assertEqual(route(task,"检测两期影像的变化区域",(size,size),"temporal"),(name,None))
            expected = "temporal-small" if name=="temporal" else name
            self.assertEqual(route(task,"检测两期影像的变化区域",(size,size),"temporal-small"),(expected,None))

    def test_explicit_whole_mask_selection(self):
        inputs = {"native":[torch.zeros(3,512,512,dtype=torch.uint8)]*2}
        with TemporaryDirectory() as d,patch.object(review,"load_model"),patch.object(review,"proposal") as propose:
            path = Path(d)
            for q,r,take in [(2621,0,True),(2621,7,True),(2622,1,False),(10,10,False),(0,5,False)]:
                original = np.zeros((512,512),np.uint8)
                original.flat[:q] = 255
                Image.fromarray(original).save(path/"mask.png")
                extra = np.zeros_like(original,bool)
                extra.flat[10000:10000+r] = True
                propose.return_value = extra
                report = experts({"task":"change"},inputs,"检测变化",path,"temporal-small")
                self.assertEqual(report["selected"],"mask-temporal.png" if take else "mask.png")
                self.assertEqual((report["qwen_pixels"],report["expert_pixels"]),(q,r))
                with Image.open(path/"mask.png") as img:
                    np.testing.assert_array_equal(np.array(img),original)
            report = experts({"task":"change"},{"native":inputs["native"][:1]},"检测变化",path,"temporal-small")
            self.assertEqual(report,dict(route="unsupported",selected="mask.png"))

    def test_mismatched_dates(self):
        im = np.zeros((512,512,3),np.uint8)
        for images in ([],[im],[im,im[:256]],[im,im.astype(np.float32)],[im]*3):
            self.assertEqual(review.predict(images,Path(".")),dict(route="unsupported",selected="mask.png"))

    def test_keep_original_and_report_disagreement(self):
        im = np.zeros((512,512,3),np.uint8)
        orig = np.zeros((512,512),np.uint8)
        orig[0,:2] = 255
        extra = np.zeros_like(orig,bool)
        extra[0,1:3] = True
        with TemporaryDirectory() as d,patch.object(review,"load_model"),patch.object(review,"proposal",return_value=extra):
            path = Path(d)
            Image.fromarray(orig).save(path/"mask.png")
            report = review.predict([im,im],path)
            self.assertEqual(report["selected"],"mask.png")
            for k in ("qwen_only","specialist_only","overlap"):
                self.assertEqual(report[k],1)
            for k,expected in (("selected",orig),("proposal",extra*255)):
                with Image.open(path/report[k]) as img:
                    np.testing.assert_array_equal(np.array(img),expected)
            with Image.open(path/report["comparison"]) as img:
                self.assertEqual(len(np.unique(np.array(img)[0,:4],axis=0)),4)
