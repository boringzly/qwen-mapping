import unittest

import numpy as np

from scripts.overnight import CROPS, MODULES, contrasts, effect, transitions


class OvernightTests(unittest.TestCase):
    def test_factorial_pairs_cover_each_arm_once(self):
        for cells,width in ((CROPS,2),(MODULES,3)):
            for i in range(width):
                pairs=contrasts(cells,i)
                self.assertCountEqual([x for pair in pairs for x in pair],list(cells))
                for a,b in pairs:
                    self.assertEqual([k for k in range(width) if cells[a][k]!=cells[b][k]],[i])
                    self.assertEqual((cells[a][i],cells[b][i]),(0,1))
        self.assertNotIn("joint77",MODULES)
        with self.assertRaises(ValueError):
            contrasts({"fresh":(0,0),"both":(1,1)},1)

    def test_effect_excludes_partial_design(self):
        pairs=contrasts(CROPS,0)
        v={"fresh":10,"land":14,"change":12}
        self.assertEqual(effect(pairs,v),"待验证")
        v["both"]=10
        self.assertEqual(effect(pairs,v),"+1.000 [-2.000, +4.000]")

    def test_case_counts_and_exact_thresholds(self):
        pos=np.array([1,10,10,11,0,0,2])
        area=np.full(len(pos),1000)
        tp=np.array([[0,1],[0,1],[3,0],[3,0],[0,0],[0,0],[0,1]])
        fp=np.array([[0,0],[0,0],[0,0],[0,0],[0,10],[1,0],[0,9]])
        data=np.stack([tp,fp,pos[:,None]-tp],axis=2)
        self.assertEqual(transitions(data,pos,area),dict(gained=3,useful=2,lost=1,
                         miss=-2,tiny=-1,reached=1,empty=0,large=1))
        data[0,1,2]+=1
        with self.assertRaises(ValueError):
            transitions(data,pos,area)
