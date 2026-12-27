import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from qwen_rs.change_consensus import reconcile
from qwen_rs.change_islands import preserve
from qwen_rs.change_presence import select
from scripts import expert_predict, consensus_change_predict as vote


class AutoConsensus(unittest.TestCase):
    def test_exact_gate(self):
        a = np.zeros((10,10),bool)
        a[:2] = True
        c = np.zeros_like(a)
        c[4,4] = True
        for q,b,d in ((1,c,c),(25,c,c),(25,~a,~a),(25,~a,c)):
            m,i = vote.review(q,a,b,d)
            np.testing.assert_array_equal(m,a)
            self.assertEqual(i,0)

    def test_matches_stored_protocol(self):
        rng = np.random.default_rng(45)
        seen = set()
        for i in range(60):
            a = rng.random((24,20))<.3
            b = rng.random(a.shape)<(.1 if i%2 else .001)
            c = rng.random(a.shape)<.13
            result,j = vote.review(80,a,b,c)
            choice = int(select(80,a.sum(),b.sum(),c.sum(),a.size)["shrink"])
            seen.add(j)
            p,t = (b,c) if choice==1 else (c,b)
            expected = a
            if choice and p.sum()>a.size//100:
                expected = reconcile(a,preserve(a,p)["bounded"],t)["vote"]
                self.assertEqual(j,choice)
            np.testing.assert_array_equal(result,expected)
        self.assertTrue({1,2}.issubset(seen))

    def test_saved_files(self):
        a = np.zeros((512,512),bool)
        a[30:300,40:300] = True
        b = a.copy()
        b[:100] = False
        c = b.copy()
        c[:130] = False
        masks = dict(joint=a,match=a,control=b,equal=c)
        with TemporaryDirectory() as tmp,patch.object(vote,"proposals",return_value=masks):
            d = Path(tmp)
            rgb = np.zeros((512,512,3),np.uint8)
            Image.fromarray(a.astype(np.uint8)*255).save(d/"mask.png")
            info = vote.predict([rgb,rgb],d)
            self.assertGreater(info["changed"],0)
            for name,y in (("mask.png",a),(info["selected"],b)):
                with Image.open(d/name) as f:
                    np.testing.assert_array_equal(np.array(f)>0,y)

    def test_auto_select(self):
        t = torch.zeros(3,512,512,dtype=torch.uint8)
        for name,task,text,images in (("consensus_change_predict","change","提取变化区域",[t,t]),
                                      ("generated_land_predict","segment","提取耕地",[t])):
            with patch("scripts."+name+".predict",return_value={"selected":"x"}) as predict:
                info = expert_predict.experts({"task":task},{"native":images},text,None,"auto-consensus")
                self.assertEqual(info["selected"],"x")
                predict.assert_called_once()
        for task,prompt,choice in (("segment","除了道路","mask.png"),("detect","风机","boxes")):
            info = expert_predict.experts({"task":task},{"native":[t]},prompt,None,"auto-consensus")
            self.assertEqual(info["selected"],choice)


if __name__=="__main__":
    unittest.main()
