from collections import Counter
import unittest

import numpy as np

from scripts.map_edge_vote import refine


class EdgeTest(unittest.TestCase):
    def test_matches_loop_and_is_invariant_to_label_names(self):
        rng = np.random.default_rng(38)
        a,b = rng.integers(0,6,(2,23,19),dtype=np.uint8)
        expected = a.copy()
        for i,j in np.ndindex(a.shape):
            s = (slice(max(0,i-4),i+5),slice(max(0,j-4),j+5))
            top = Counter(a[s][b[s]==b[i,j]]).most_common(2)
            if len(top)==1 or top[0][1]>top[1][1]:
                expected[i,j] = top[0][0]
        np.testing.assert_array_equal(refine(a,b),expected)
        np.testing.assert_array_equal(refine(a,5-b),expected)
        np.testing.assert_array_equal(refine(a,np.full_like(a,2)),refine(a,np.zeros_like(a)))

    def test_tied_vote_and_no_generated_classes(self):
        a = np.array([[0,0,2,2]],np.uint8)
        np.testing.assert_array_equal(refine(a,np.ones_like(a)),a)
        a[0,1] = 2
        np.testing.assert_array_equal(refine(a,np.full_like(a,6)),np.full_like(a,2))
        np.testing.assert_array_equal(refine(a,10-a),a)
