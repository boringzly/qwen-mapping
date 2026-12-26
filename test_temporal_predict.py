from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.expert_predict import route
from scripts import temporal_predict as review


class TemporalReviewTests(TestCase):
    def test_only_change(self):
        for task,size,name in (("detect",512,"boxes"),("segment",512,"unsupported"),
                               ("change",512,"temporal"),("change",1024,"temporal"),
                               ("change",768,"unsupported")):
            self.assertEqual(route(task,"检测两期影像的变化区域",(size,size),"temporal"),(name,None))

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
