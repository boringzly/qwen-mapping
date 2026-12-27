import unittest

import numpy as np

from qwen_rs.change_size import MODES, choices


class ChangeSize(unittest.TestCase):
    def test_boundary(self):
        x = np.array([0,10,11,11,11,11])
        v = choices(x,np.array([20,11,0,10,11,11]),np.array([20,11,0,11,10,11]),np.full(6,1000))
        self.assertEqual(tuple(v),MODES)
        self.assertEqual(v["control"].tolist(),[0,0,1,1,1,1])
        self.assertEqual(v["equal"].tolist(),[0,0,2,2,2,2])
        self.assertEqual(v["switch"].tolist(),[0,0,2,2,1,1])
        self.assertEqual(v["protect"].tolist(),[0,0,0,0,1,1])
        self.assertEqual(v["confirm"].tolist(),[0,0,2,2,2,1])

    def test_native_sizes(self):
        n = np.array([512**2,1024**2])
        x = np.array([3000,3000])
        self.assertEqual(choices(n,x,x,n)["switch"].tolist(),[1,2])
        for mode,r in choices(x,x,x,n).items():
            self.assertEqual(r[1],0,mode)

    def test_invalid(self):
        a = np.array([100])
        for b in (a+1,-a,a.astype(float),np.array([1,2])):
            for i in range(3):
                args = [a,a,a,a]
                args[i] = b
                with self.assertRaises(ValueError):
                    choices(*args)
