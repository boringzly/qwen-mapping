import unittest

import numpy as np

from scripts.land_recovery import partitions, metrics


class Recovery(unittest.TestCase):
    def test_all_six_cases(self):
        x = np.array([[[0,1,1,1,1,0,1]],[[0,0,1,1,0,0,0]]],np.uint8)
        y = np.array([[1,1,1,0,0,0,255]],np.uint8)
        a = np.array([[1,0,0,0,1,1,1]],np.uint8)
        s,r = partitions(x,y,1,dict(model=a))
        self.assertEqual(s.tolist(),[1]*6)
        prior = dict(fn=[1,0,0,0],fp=[1,0,0,0])
        c = metrics(s,r["model"],dict(tp=1,fp=2,fn=2,empty_fp=0),prior)
        self.assertEqual(c["recovered"],prior["fn"])
        self.assertEqual(c["cleared"],prior["fp"])
        for name in ("lost","new_fp","disputed_fp","disputed_fn"):
            self.assertEqual(c[name],1)

    def test_empty(self):
        y = np.array([[0,255,4,2]],np.uint8)
        x = np.ones((3,1,4),np.uint8)
        s,r = partitions(x,y,1,dict(model=np.zeros_like(y)))
        self.assertEqual(r["model"][10:].tolist(),[0,0,0,3,0])
        self.assertEqual(s[3],3)
        s,r = partitions(1-x,y,1,dict(model=x[0]))
        self.assertEqual((s[-1],r["model"][-1],r["model"][5]),(3,3,3))

    def test_prior_members(self):
        rng = np.random.default_rng(25)
        x = rng.integers(0,3,(5,28,28),dtype=np.uint8)
        y = rng.integers(0,3,(28,28),dtype=np.uint8)
        y[::6]=255
        for k,a in enumerate(x):
            s,r = partitions(x,y,1,{k:a})
            self.assertEqual((r[k][0],r[k][2],r[k][3],r[k][5]),(0,s[2],s[3],0))
            self.assertFalse(r[k][6:14].any())

    def test_mismatch(self):
        y = np.array([[1,0]],np.uint8)
        x = np.zeros((3,1,2),np.uint8)
        s,r = partitions(x,y,1,dict(model=y))
        self.assertEqual(r["model"][6:10].tolist(),[0,0,0,1])
        with self.assertRaises(ValueError):
            metrics(s,r["model"],dict(tp=0,fp=0,fn=1,empty_fp=0),dict(fn=[0,0,0,1],fp=[0]*4))
        with self.assertRaises(ValueError):
            partitions(x,y,1,dict(model=y*255))
