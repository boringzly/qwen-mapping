import unittest

import numpy as np
import torch

from scripts.flow_panel import MODES, masks, summarize


class FlowTest(unittest.TestCase):
    def test_fixed_residual_before_resize(self):
        z = torch.tensor([[[[-1., -.4, .4, 1.]]]])
        pred = dict(task="change",output=-z)
        saved = dict(final=-z,preflow=z,prior=z+2)
        out = masks(pred,saved,(4,1))
        for name,bits in zip(MODES,("1100","1111","0011","0101"),strict=True):
            self.assertEqual(out[name].tolist(),[[int(x) for x in bits]])
        torch.testing.assert_close(saved["preflow"],z)
        self.assertTrue(all(not m.any() and m.shape==(2,3)
                            for m in masks(dict(task="detect"),{},(3,2)).values()))

    def test_balanced_misses_and_area(self):
        cases = [dict(p=p,n=10000) for p in (0,10,90,101)]
        records = [dict(counts=dict(final=a, prior=b, preflow=a, limited=b)) for a,b in
                   [([0,3],[0,100]),([0,0],[2,2]),([9,0],[0,0]),([60,9],[60,9])]]
        rows = summarize(cases,records)
        self.assertEqual(rows["tiny"]["final"]["missed"],1)
        self.assertEqual(rows["empty"]["prior"]["large"],1)
        self.assertEqual(rows["larger"]["final"]["n"],1)
        q = rows["small"]["limited"]
        self.assertEqual((q["lost"],q["gained"],q["usable"]),(1,1,1))
        self.assertAlmostEqual(q["iou"],2/102)
        np.testing.assert_allclose(rows["small"]["preflow"]["delta"],[0]*3)


if __name__=="__main__":
    unittest.main()
