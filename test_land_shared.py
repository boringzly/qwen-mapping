import unittest

import numpy as np

from scripts.land_shared import inspect


class SharedLabels(unittest.TestCase):
    def test_nested_candidates(self):
        maps = np.zeros((25,5,20),np.uint8)
        y = np.zeros(maps.shape[1:],np.uint8)
        y[0,:3] = 1
        y[-1,-1] = 255
        maps[:,0,0] = 2
        maps[15,0,1] = 1
        maps[24,0,2] = 1
        maps[:,1,0] = 1
        maps[:22,1,1] = 1
        maps[:15,1,2] = 1
        maps[:,-1,-1] = 1
        v,failed,distance,conf,same = inspect(maps,y,1,maps[17])
        self.assertEqual(failed.tolist(),[[3,3],[2,2],[1,1]])
        self.assertEqual(v[0].tolist(),[0,3,3])
        self.assertEqual(v[-1].tolist(),[1,1,2])
        self.assertEqual(same.sum(),1)
        self.assertEqual(same[2],1)
        self.assertEqual(conf[0,2],1)
        self.assertEqual(conf[1,0],1)
        self.assertEqual(distance.tolist(),[[1,0,0,0],[1,0,0,0]])

    def test_no_positives(self):
        maps = np.ones((25,5,20),np.uint8)
        y = np.zeros(maps.shape[1:],np.uint8)
        data = inspect(maps,y,1,maps[0])
        self.assertEqual(data[2].tolist(),[[0,0,0,0],[0,0,0,100]])
        data = inspect(1-maps,1-y,1,1-maps[0])
        self.assertEqual(data[2].tolist(),[[0,0,0,100],[0,0,0,0]])

    def test_no_wrap(self):
        maps = np.zeros((25,4,35),np.uint8)
        y = np.zeros(maps.shape[1:],np.uint8)
        y[0,[0,10,15]] = 1
        maps[:,1,[16,34]] = 1
        data = inspect(maps,y,1,maps[0])
        self.assertEqual(data[2].tolist(),[[1,1,1,0],[1,0,1,0]])
