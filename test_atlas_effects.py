import unittest

import numpy as np

from scripts.atlas_effects import (
    MODULES, NAMES, aggregate_draws, boundary_stability, main_effect, paired_recoveries,
    common_misses, repeated_events,
)


class FactorTests(unittest.TestCase):
    def test_common_misses_exclude_hits_and_distinguish_off_target_predictions(self):
        counts = np.zeros((6, 4, 3), dtype=int)
        counts[1, :, 1] = 1
        counts[2, :1, 1] = 1
        counts[3, :3, 1] = 1
        counts[4, 3, 0] = 1
        counts[:, :, 2] = 1 - counts[:, :, 0]
        selected = np.array([True, True, True, True, True, False])
        self.assertEqual(common_misses(counts, selected), (5, 4, 1, 1, 2))
        self.assertEqual(common_misses(counts, ~selected), (1, 1, 1, 0, 0))
        with self.assertRaises(ValueError):
            common_misses(counts[:, :3], selected)

    def test_boundary_omissions_keep_empty_predictions_in_precision(self):
        cube = np.zeros((3, 4, 7), dtype=int)
        cube[:2, :, 6] = 10
        cube[:, :, 4] = 10
        cube[0, :, 3] = cube[0, :, 5] = [1, 4, 1, 5]
        cube[1, :, 3] = cube[1, :, 5] = [3, 2, 4, 3]
        count, up, down, a, b = boundary_stability(cube)
        self.assertEqual((count, up, down), (2, 1, 1))
        np.testing.assert_allclose(a, (8, -20/3, 20))
        np.testing.assert_allclose(b, (12, -20/3, 80/3))
        cube[0, 3, 6] = 8
        with self.assertRaises(ValueError):
            boundary_stability(cube)

    def test_matched_recoveries_require_same_images_and_correct_controls(self):
        pos = np.array([1, 10, 10, 2, 1, 0, 0, 11])
        tp = np.array([[0,1,0,1],[0,1,1,0],[1,0,0,1],[0,0,0,0],
                       [0,0,0,0],[0,0,0,0],[0,0,0,0],[0,1,0,1]])
        fp = np.zeros_like(tp)
        fp[0, 1] = 10
        fp[5] = [0,1,0,2]
        fp[6] = [1,0,1,0]
        counts = np.stack([tp, fp, pos[:, None]-tp], axis=2)
        area = np.full_like(pos, 1000)
        result = repeated_events(counts, pos, area)
        self.assertEqual(result["小变化找回"], (2, 2, 1))
        self.assertEqual(result["其中 IoU ≥10%"], (1, 2, 0))
        self.assertEqual(result["小变化丢失"], (1, 1, 0))
        self.assertEqual(result["对照和联合均全漏"], (2, 2, 2))
        self.assertEqual(result["其中极小变化"], (1, 1, 1))
        self.assertEqual(result["空标注新增响应"], (1, 1, 1))
        self.assertEqual(result["空标注响应消失"], (1, 1, 1))
        counts[0, 3, 0] = 0
        with self.assertRaises(ValueError):
            repeated_events(counts, pos, area)

    def test_paired_recoveries_separate_weak_hits_and_empty_responses(self):
        pos = np.array([10, 100, 5, 0, 0, 500])
        area = np.full_like(pos, 10000)
        counts = np.zeros((len(pos), len(NAMES), 3), dtype=int)
        for i, name in enumerate(NAMES):
            if MODULES[name][2]:
                counts[:, i, 0] = [1, 1, 0, 0, 0, 100]
                counts[:, i, 1] = [0, 0, 0, 1, 100, 0]
            else:
                counts[:, i, 0] = [0, 0, 1, 0, 0, 0]
            counts[:, i, 2] = pos - counts[:, i, 0]
        events = list(paired_recoveries(counts, pos, area))
        self.assertEqual(len(events), 12)
        for label, pair, *values in events:
            expected = [2, 1, 1, 0, 2, 1] if label == "小变化解码" else [0]*6
            self.assertEqual(values, expected, pair)

    def test_draws_are_paired_and_deterministic(self):
        v = np.arange(9)
        x = np.column_stack((v, 3*v, v+2))
        a = aggregate_draws(x, 45)
        self.assertEqual(a.shape, (46, 3))
        np.testing.assert_array_equal(a[0], x.sum(0))
        np.testing.assert_array_equal(a, aggregate_draws(x, 45))
        np.testing.assert_array_equal(a[:, 1], 3*a[:, 0])
        np.testing.assert_array_equal(a[:, 2]-a[:, 0], 18)

    def test_main_effect_and_interaction(self):
        values = np.array([a+2*b-3*c+4*a*c for a,b,c in map(MODULES.get, NAMES)])
        scores = np.arange(10)[:,None]+values
        for axis,expected in enumerate((3,2,-1)):
            np.testing.assert_allclose(main_effect(scores, axis), [expected]*3)
        with self.assertRaises(ValueError):
            main_effect(scores[:,:-1], 1)

    def test_distinguish_estimate_from_resamples(self):
        scores = np.array([MODULES[n][0] for n in NAMES])*np.array([9,1,2,3])[:,None]
        np.testing.assert_allclose(main_effect(scores,0), [9,1.05,2.95])
