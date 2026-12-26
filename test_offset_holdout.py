import unittest

import numpy as np

from scripts.offset_holdout import offsets,contrast,sensitivity,worker


class OffsetHoldout(unittest.TestCase):
    def test_held_group_never_votes(self):
        groups={i:[(i,i)]*3 for i in range(4)}
        before=offsets(groups)
        groups[1]=[(20,20)]*10
        after=offsets(groups)
        self.assertEqual(before[1],after[1])
        self.assertNotEqual(before[0],after[0])

    def test_uniform_and_displaced_edge(self):
        y=np.zeros((512,512),np.uint8)
        y[220:]=6
        image=np.zeros((512,512,3),np.uint8)
        image[214:]=255
        v=contrast(image,y,(-6,0))
        self.assertEqual(v[6].tolist(),[460,0,460,0])
        self.assertTrue(np.array_equal(v[0],v[6]))
        self.assertEqual(sensitivity(y,(-6,0))[6].tolist(),[286*512,292*512])
        y[:220]=255
        self.assertEqual(contrast(image,y,(-6,0)).sum(),0)

    def test_no_access_to_validation(self):
        with self.assertRaises(Exception):
            worker(({"split":"val"},(0,0)))
