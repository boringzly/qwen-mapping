import unittest
import numpy as np
from scripts.fusion_sam import repair


class FusionSamTests(unittest.TestCase):
    def setUp(self):
        self.code = np.zeros((18,30),np.uint8)
        self.code[:,:10] = 1
        self.code[:,11:] = 2
        self.left = self.code==1
        self.right = self.code==2
        self.other = self.code==0
        self.proposal = self.left.copy()
        self.proposal[:,10:13] = True

    def test_boundary_only(self):
        far = self.proposal.copy()
        far[:,19] = True
        maps,stats = repair(self.code,[(1,self.left,far,.9)])
        self.assertEqual(stats["accepted"],1)
        np.testing.assert_array_equal(maps["expand"]==1,self.proposal)
        np.testing.assert_array_equal(maps["mutual"],self.code)
        self.assertTrue(np.all(maps["expand"][:,19]==2))

    def test_mutual_and_owner(self):
        other = self.right.copy()
        other[:,11] = False
        props = [(1,self.left,self.proposal,.9),(2,self.right,other,.8)]
        for order in (props,props[::-1]):
            out,st = repair(self.code,order)
            self.assertEqual((st["expand"],st["mutual"]),(36,18))
            self.assertTrue((out["mutual"][:,10]==0).all())
            self.assertTrue((out["mutual"][:,11]==1).all())
            self.assertTrue((out["expand"][:,12]==2).all())

    def test_conflict(self):
        code = self.code.copy()
        left = code==1
        code[:,21:] = 0
        right = code==2
        props = [(1,left,left|self.other,.9),(2,right,right|self.other,.9)]
        for order in (props,props[::-1]):
            result,_ = repair(code,order)
            np.testing.assert_array_equal(result["expand"],code)

    def test_rejected_masks(self):
        props = [(1,self.left,self.proposal,.64),(0,self.other,self.left,1.)]
        result,stats = repair(self.code,props)
        self.assertEqual(stats["accepted"],0)
        for a in result.values():
            np.testing.assert_array_equal(a,self.code)
        with self.assertRaises(ValueError):
            repair(self.code,[(1,self.left,self.left,float("nan"))])
