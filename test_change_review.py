import unittest
import numpy as np

from qwen_rs.change_review import POLICIES, review, select


class ReviewTests(unittest.TestCase):
    def test_fixed_actions(self):
        # Exactly one percent, no response, or too large. All actions are contractions.
        for q in (0,1,5,10,11):
            for a in (0,1,4,5,10,11):
                for b in (0,1,4,5,10,11):
                    routes = review(q,a,b,1000)
                    self.assertEqual(tuple(routes),POLICIES)
                    for name,got in routes.items():
                        expected = 0<q<=10 and a<q
                        if a==0 and name!="shrink":
                            expected &= b==0
                        if a>0 and name!="clear":
                            expected &= 0<b<q
                        self.assertEqual(got,expected,(q,a,b,name))

    def test_grid_uses_area_only(self):
        q,a,b = np.zeros((3,32,32),bool)
        q[2,:9] = a[3,:4] = b[31,:2] = True
        chosen = select("both",q,a,b)
        np.testing.assert_array_equal(chosen,a)
        chosen.fill(False)
        self.assertTrue(a.any())
        b.fill(False)
        np.testing.assert_array_equal(select("both",q,a,b),q)
        np.testing.assert_array_equal(select("clear",q,a,b),a)

    def test_arrays(self):
        q = np.array([1,5,8,0,11])
        proposals = np.array([0,1,0,0,2])
        vs = np.array([1,1,0,1,1])
        out = review(q,proposals,vs,np.full_like(q,1000))
        np.testing.assert_array_equal(out["both"],[0,1,1,0,0])
        np.testing.assert_array_equal(out["both"],out["clear"] & out["shrink"])

    def test_invalid(self):
        a = np.ones((5,5),bool)
        for policy,x in (("both",a[:4]),("both",a.astype(int)),("bad",a)):
            with self.assertRaises(ValueError):
                select(policy,a,a,x)
        for x in (-1,101,1.1,[0]):
            with self.assertRaises(ValueError):
                review(1,0,x,100)
