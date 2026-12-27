import unittest

import numpy as np

from qwen_rs.map_anchors import MODES, RADIUS, review


def exhaustive(image,direct,generated,local):
    """Slow per-pixel oracle using an expanding set of reachable positions."""
    out = {k:local.copy() for k in MODES}
    h,w = direct.shape
    img = image.astype(int)
    count = 0
    for y,x in zip(*np.where(direct!=local)):
        reached = {(y,x):0}
        for _ in range(RADIUS):
            update = dict(reached)
            for (j,i),cost in reached.items():
                for a in range(max(0,j-1),min(h,j+2)):
                    for b in range(max(0,i-1),min(w,i+2)):
                        jump = int(np.abs(img[j,i]-img[a,b]).sum())
                        update[a,b] = min(update.get((a,b),1000),max(jump,cost))
            reached = update
        choices = []
        for k in (direct[y,x],local[y,x]):
            costs = [(max(abs(y-j),abs(x-i)),int(np.abs(img[y,x]-img[j,i]).sum()),cost)
                     for (j,i),cost in reached.items() if direct[j,i]==generated[j,i]==k]
            if costs:
                choices.append(np.min(costs,axis=0))
        if len(choices)==2:
            count += 1
            for k,prefer in zip(MODES,choices[0]<choices[1],strict=True):
                if prefer:
                    out[k][y,x] = direct[y,x]
    return out,count


class AnchorTests(unittest.TestCase):
    def test_random_oracle(self):
        rng = np.random.default_rng(92)
        for shape in ((1,8),(9,1),(5,7),(11,8),(7,10)):
            rgb = rng.integers(0,256,(*shape,3),dtype=np.uint8)
            a = rng.integers(0,4,shape,dtype=np.uint8)
            b = rng.integers(0,4,shape,dtype=np.uint8)
            z = np.where(rng.random(shape)<.55,b,a)
            data = (rgb,a,b,z)
            orig = [v.copy() for v in data]
            result,n = review(*data)
            wanted,total = exhaustive(*data)
            self.assertEqual(total,n)
            for k in MODES:
                np.testing.assert_array_equal(result[k],wanted[k])
            for u,v in zip(data,orig,strict=True):
                np.testing.assert_array_equal(u,v)

    def test_maximum_edge_and_color_disagree(self):
        # The same RGB color reappears on the far side of a strong edge.
        rgb = np.repeat(np.uint8([[50,40,30,255,30]])[...,None],3,2)
        a = np.uint8([[0,0,0,1,1]])
        b = np.uint8([[0,1,1,0,1]])
        z = np.uint8([[0,0,1,1,1]])
        out,n = review(rgb,a,b,z)
        self.assertEqual(n,1)
        self.assertEqual([int(out[k][0,2]) for k in MODES],[1,1,0])

    def test_no_wrap_or_missing_class(self):
        a = np.uint8([[0,0,0,0,0,0,1]])
        b = np.uint8([[1,0,0,0,0,0,1]])
        out,n = review(np.zeros((1,7,3),np.uint8),a,b,b)
        self.assertEqual(n,0)
        for v in out.values():
            np.testing.assert_array_equal(v,b)

    def test_diagonal_ties(self):
        a = np.zeros((9,9),np.uint8)
        b = np.full_like(a,3)
        b[0,0],a[-1,-1] = 0,3
        z = a.copy()
        z[4,4] = 3
        got,n = review(np.zeros((9,9,3),np.uint8),a,b,z)
        self.assertEqual(n,1)
        for m in got.values():
            np.testing.assert_array_equal(m,z)

    def test_bad_grid_and_class(self):
        x = np.zeros((2,3,3),np.uint8)
        a = x[:,:,0]
        for v in [(x,a,a,a+1),(x,a,a+11,a),(x,a,a,a[:1]),(x.astype(float),a,a,a)]:
            with self.assertRaises(ValueError):
                review(*v)


if __name__=="__main__":
    unittest.main()
