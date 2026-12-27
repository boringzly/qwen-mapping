import unittest

import numpy as np

from scripts.transfer_controls import TARGETS, difference, localization


class ControlTest(unittest.TestCase):
    def test_change_review_strong_is_weight_only(self):
        from scripts.transfer_agreement import TEACHERS
        for prefix in ("p_", "q_"):
            self.assertEqual(TEACHERS[prefix+"strong"], "both")
            self.assertEqual(difference(prefix+"both", prefix+"strong"), "weight")
            for name in ("both", "all", "change"):
                self.assertEqual(TEACHERS[prefix+name], name)
            self.assertNotIn(prefix+"vision", TEACHERS)
            self.assertNotIn(prefix+"sam", TEACHERS)

    def test_match(self):
        for target,controls in TARGETS.items():
            for source in controls:
                self.assertIn(difference(source,target),("mode","weight","vision_lr"))
        self.assertEqual(difference("p_both","p_all"),"mode")
        self.assertEqual(difference("q_both","q_strong"),"weight")
        self.assertEqual(difference("q_both","q_visual_kd"),"vision_lr")
        with self.assertRaises(ValueError):
            difference("q_both","p_all")
        with self.assertRaises(ValueError):
            difference("p_land","p_strong")

    def test_all_bins(self):
        # All 16 pairs, equality at both IoU thresholds and the 1% area cutoff.
        def counts(t):
            return [t,0,100-t,100,10000]
        pairs = [(counts(i),counts(j)) for i in (0,1,10,50) for j in (0,1,10,50)]
        pairs.append(([0,0,0,0,1000],[0,90,0,0,1000]))
        pairs.append(([0,0,100,100,9999],[100,0,0,100,9999]))
        a,b = np.asarray(pairs).transpose(1,0,2)
        result = localization(a,b)
        self.assertEqual(result["matrix"],[[1]*4]*4)
        self.assertEqual(result["gained_half"],3)
        self.assertEqual(result["lost_reached"],4)
        b[0,3] += 1
        with self.assertRaises(ValueError):
            localization(a,b)

    def test_false_positives_affect_threshold(self):
        a = np.array([[5,0,5,10,1000],[1,0,9,10,1000]])
        b = a.copy()
        b[:,1] = 1
        result = localization(a,b)
        self.assertEqual(result["lost_half"],1)
        self.assertEqual(result["lost_reached"],1)
        b[0,2] += 1
        with self.assertRaises(ValueError):
            localization(a,b)


if __name__ == "__main__":
    unittest.main()
