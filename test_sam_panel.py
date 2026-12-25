import unittest
import numpy as np
import torch
from scripts.sam_refine import refine, prompts, MODES
from scripts.sam_panel import evaluate, summarize


class SamPanelTests(unittest.TestCase):
    def test_empty_and_weak(self):
        z=np.full((32,72),-2.)
        rgb=np.zeros((*z.shape,3),np.uint8)
        self.assertFalse(any(a.any() for a in refine(z,[rgb],None)[0].values()))
        z[5:9,20:24]=-.2
        self.assertFalse(prompts(z,False))
        items=prompts(z,True)
        self.assertEqual(len(items),1)
        self.assertTrue(items[0][-1])
        masks,stats=refine(z,[rgb,rgb+1],lambda im,p: (np.array([p[0][0] if im.any() else z>2]),[.9]))
        self.assertFalse(masks["edge"].any())
        self.assertEqual(masks["recover"].sum(),16)
        self.assertEqual(stats["restored"],1)

    def test_preserve_noisy_and_confident_regions(self):
        z=np.full((40,40),-3.)
        z[8:32,8:32]=3.
        z[8:10,8:32]=.15
        rgb=np.zeros((*z.shape,3),np.uint8)
        candidate=z>0
        candidate[:12]=False
        masks,_=refine(z,[rgb],lambda im,p: ([candidate],[.95]))
        self.assertEqual(masks["base"].sum(),24*24)
        self.assertEqual(masks["edge"].sum(),22*24)
        self.assertEqual(masks["object"].sum(),20*24)
        self.assertTrue(np.array_equal(masks["recover"],masks["edge"]))
        weak,_=refine(z,[rgb],lambda im,p: ([candidate],[.25]))
        self.assertTrue(all(np.array_equal(m,z>=0) for m in weak.values()))

    def test_ignore_and_panel(self):
        masks={k:np.ones((2,2),bool) for k in MODES}
        c=evaluate(masks,torch.tensor([[-1.,0.],[1.,0.]]),True)
        self.assertEqual(c["base"]["fp"],2)
        with self.assertRaises(ValueError):
            summarize([])
        rows=[]
        for i in range(584):
            positive=1 if i<200 or i>=360 else 0
            metrics={m:dict(tp=positive,fp=0,fn=0,gold_edges=1,pred_edges=1,pred_hit=1,gold_hit=1) for m in MODES}
            rows.append(dict(index=i,pixels=1000 if i<456 else 500,positive=positive,
                             source=f"{1+i//20}@{i%20}" if i<200 else None,route_ok=True,stats={},metrics=metrics))
        report=summarize(rows)
        self.assertEqual(report["rows"]["base"]["macro"],1.)
        self.assertEqual(report["rows"]["recover"]["small10"],224)
        self.assertEqual(report["effects"]["edge − base"]["small"],[0.,0.,0.])
