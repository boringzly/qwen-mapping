import unittest
import numpy as np
from qwen_rs.nonempty_change import MODES, decisions, select
from qwen_rs.temporal_review import choices


class NonemptyChange(unittest.TestCase):
    def test_small(self):
        for j,m,expect in [(5,0,[1,0,0,1,0]),(5,3,[1,0,1,2,2]),(5,5,[1,0,1,1,1]),
                           (5,8,[1,0,1,1,1]),(5,10,[1,0,0,1,0]),(5,11,[1,0,0,1,0])]:
            self.assertEqual(list(decisions(10,j,m,1000).values()),expect)

    def test_preserve_clears_large_and_ties(self):
        for q,j,m,idx in [(10,0,9,1),(11,0,9,1),(11,8,0,2),(11,8,8,1),(10,10,1,0),(0,0,0,0)]:
            self.assertEqual(list(decisions(q,j,m,1000).values()),[idx]*5)

    def test_grid(self):
        q,j,m = np.indices((15,15,15))
        n = np.full_like(q,1000)
        results = decisions(q,j,m,n)
        baseline = choices(q,j,m,n)["compact"]
        np.testing.assert_array_equal(results["compact"],baseline)
        areas = np.stack((q,j,m),axis=0)
        def picked(idx):
            return np.take_along_axis(areas,idx[None],axis=0)[0]
        for ix in results.values():
            self.assertFalse(((ix!=baseline)&((q>10)|(j>=q)|(j==0))).any())
            np.testing.assert_array_equal(picked(ix)==0,picked(baseline)==0)
        self.assertTrue((picked(results["smaller"])<=picked(baseline)).all())

    def test_native_binary(self):
        q,j,m = np.zeros((3,512,512),bool)
        q[:2,:8],j[9,:12],m[14,:5] = True,True,True
        a,ix = select("joint_check", q,j,m)
        self.assertEqual(ix,2)
        np.testing.assert_array_equal(a,m)
        self.assertFalse(np.shares_memory(a,m))
        for bad in (m[:12],m.astype(int),m[0]):
            with self.assertRaises(ValueError):
                select("joint_check",q,j,bad)

    def test_invalid(self):
        for args in ((500,1,-1,1000),(5,1,1001,1000),(5,10,1.,1000),(1,0,1,0),([5],5,5,1000)):
            with self.assertRaises(ValueError):
                decisions(*args)


if __name__ == "__main__":
    unittest.main()
