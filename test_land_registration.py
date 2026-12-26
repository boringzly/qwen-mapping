import unittest
from unittest.mock import patch

import numpy as np

from scripts.land_registration import labels,initialize,ARMS
from scripts.offset_gallery import edges


class LandRegistration(unittest.TestCase):
    def setUp(self):
        self.y=np.zeros((512,512),np.uint8)
        self.y[88:115,90:105]=6
        self.y[144:192,:49]=255
        self.x={"accepted":True,"offset":[-8,2]}
        self.center=[-6,-1]

    def test_matched(self):
        original=self.y.copy()
        result=labels(self.y,self.x,self.center)
        self.assertTrue(np.array_equal(original,self.y))
        self.assertTrue(np.array_equal(result==255,np.broadcast_to(result[0]==255,result.shape)))
        self.assertTrue((result[:,-8:]==255).all())
        self.assertTrue((result[:,:,:3]==255).all())
        for r,(row,col) in zip(result,[(88,90),(80,92),(86,93)]):
            a,b=np.nonzero(r==6)
            self.assertEqual((a.min(),b.min()),(row,col))
            self.assertEqual(len(a),27*15)

    def test_rejected(self):
        self.x["accepted"]=False
        self.assertTrue((labels(self.y,self.x,self.center)==self.y).all())

    def test_ignored_edges(self):
        points=edges(self.y)[:,:,3]
        self.assertEqual(points[88,90],255)
        self.assertEqual(points[144:,0:60].max(),0)
        self.assertEqual(points[0].max(),0)

    def test_branches(self):
        from types import SimpleNamespace
        models={k:SimpleNamespace(sam=SimpleNamespace(mode=k)) for k in ("detector","interactive","dual")}
        with patch("scripts.land_registration.dense.initialize",return_value=(models,dict.fromkeys(models))):
            nets,opts=initialize()
        self.assertEqual(tuple(nets),ARMS)
        self.assertEqual(tuple(opts),ARMS)
        self.assertTrue(all(x.sam.mode=="dual" for x in nets.values()))
