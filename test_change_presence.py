import unittest

import numpy as np

from qwen_rs.change_presence import select, MODES
from qwen_rs.change_size import choices


class Presence(unittest.TestCase):
    def test_fixed_examples(self):
        q = np.array([100,101,101,101,101,101,101])
        old = np.array([30,30,0,0,90,51,129])
        c = np.array([101,22,101,42,43,70,120])
        e = np.array([101,0,105,0,21,80,110])
        n = np.full_like(q,10000)
        z = select(q,old,c,e,n)
        self.assertEqual(tuple(z),MODES)
        for k,want in dict(confirm=[0,2,1,2,2,2,1],rescue=[0,0,1,2,2,2,1],
                           stable=[0,0,0,0,2,2,1],shrink=[0,0,0,0,2,0,1]).items():
            np.testing.assert_array_equal(z[k],want)

    def test_support_and_gates(self):
        rng = np.random.default_rng(132)
        n = rng.choice([512**2,1024**2],size=3000)
        q,old,c,e = [rng.choice([0,1,130,500,2000,3000,16000],size=len(n)) for _ in range(4)]
        z = select(q,old,c,e,n)
        np.testing.assert_array_equal(z["confirm"],choices(q,c,e,n)["confirm"])
        for k,i in z.items():
            a = np.stack((old,c,e),1)[np.arange(len(n)),i]
            self.assertTrue((i[q*100<=n]==0).all())
            if k!="confirm":
                self.assertTrue((a[old>0]>0).all())
            if k in ("stable","shrink"):
                np.testing.assert_array_equal(a==0,old==0)
            if k=="shrink":
                self.assertTrue((a<=old).all())

    def test_no_invalid_area(self):
        b = np.array([2,3])
        for bad in (b[:1],-b,b+3,b.astype(float)):
            with self.assertRaises(ValueError):
                select(b,bad,b,b,b)
