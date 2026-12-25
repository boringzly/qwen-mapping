from itertools import combinations
import unittest
from scripts.empty_land_audit import bounds


class AreaBoundsTest(unittest.TestCase):
    def test_overlap_extrema_match_all_possible_placements(self):
        grid=[0,0,0,1,1,2]
        for size in range(len(grid)+1):
            options=list(combinations(range(len(grid)),size))
            for i,(lower,upper) in enumerate(bounds([3,2,1,0],size)):
                counts=[sum(grid[j]==i for j in subset) for subset in options]
                self.assertEqual((lower,upper),(min(counts),max(counts)))

    def test_group_constraints(self):
        left=bounds([8,2],9)
        right=bounds([2,8],0)
        self.assertEqual(left[0][0]+right[0][0],7)
        self.assertEqual(bounds([10,10],9)[0][0],0)
