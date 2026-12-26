"""Small synthetic checks for the training-only peer offset experiment."""
import unittest

import numpy as np

from scripts import land_group as study, land_peers as peers, land_registration as reg
from scripts.map_data import key


class PeerTests(unittest.TestCase):
    def test_median_and_radius(self):
        self.assertIsNone(peers.estimate([(1,2),(3,4)]))
        result = peers.estimate([(2,4),(1,4),(10,10)])
        self.assertEqual(result,dict(offset=[2,4],tight=True,votes=3))
        self.assertFalse(peers.estimate([(0,0),(3,3),(6,6)])["tight"])

    def test_leave_one_tile_out(self):
        rows = [dict(group=i//4,images=[str(i)],dataset="land-cover-v2",split="train") for i in range(16)]
        index = {key(r):dict(accepted=True,offset=[r["group"],1]) for r in rows}
        index[key(rows[0])]["offset"] = [14,12]
        index[key(rows[5])]["accepted"] = False
        p = peers.predict(rows,index)
        self.assertEqual(p[key(rows[0])]["offset"],[0,1])
        self.assertEqual(p[key(rows[0])]["votes"],3)
        self.assertEqual(p[key(rows[0])]["anchor"],[2,1])
        self.assertNotIn(key(rows[4]),p)
        self.assertIn(key(rows[5]),p)
        rows[0]["split"] = "val"
        with self.assertRaises(ValueError):
            peers.predict(rows,index)

    def test_policy(self):
        index = dict(a=dict(accepted=True,eligible=True),b=dict(accepted=False,eligible=False),
                     c=dict(accepted=False,eligible=True),d=dict(accepted=False,eligible=True))
        proposals = {k:dict(offset=[-4,0],anchor=[-6,-1],tight=False) for k in index}
        proposals["d"]["offset"] = [-6,-1]
        self.assertEqual(study.extra_offsets(index,proposals),{"c":(False,(2,1))})

    def test_shared_margins_and_no_wrap(self):
        y = np.zeros((512,512),np.uint8)
        y[100,100] = 6
        y[80,80] = 255
        y[-1,-1] = 10
        before = y.copy()
        for tight in [True,False]:
            ys = study.masks(y,dict(accepted=False,eligible=True),[-6,-1],(tight,(2,1)))
            self.assertTrue((ys[:,:2]==255).all() and (ys[:,:,0]==255).all())
            self.assertTrue((ys[:,80,80]==255).all() and (ys[:,82,81]==255).all())
            self.assertTrue(np.all((ys==255)==(ys[:1]==255)))
            np.testing.assert_array_equal(ys[1],ys[2 if tight else 0])
            self.assertEqual(ys[0,100,100],6)
            self.assertEqual(ys[2,102,101],6)
            self.assertFalse((ys[2]==10).any())
        np.testing.assert_array_equal(y,before)

    def test_previous_policy_unchanged(self):
        y = np.zeros((512,512),np.uint8)
        y[40:90] = 5
        item = dict(accepted=True,eligible=True,offset=[-5,0])
        ys = study.masks(y,item,[-6,-1],None)
        expected = reg.labels(y,item,[-6,-1])[2]
        for target in ys:
            np.testing.assert_array_equal(expected,target)
        with self.assertRaises(ValueError):
            study.masks(y,item,[-6,-1],(True,(2,1)))


if __name__ == "__main__":
    unittest.main()
