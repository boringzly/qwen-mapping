import unittest

import numpy as np

from qwen_rs.change_islands import MODES, preserve


class Islands(unittest.TestCase):
    def setUp(self):
        self.old = np.zeros((100,100),bool)
        self.new = np.zeros_like(self.old)

    def test_detached_only_and_partial(self):
        a,b = self.old,self.new
        a[:10,:10] = True
        a[25:27,25:27] = True
        b[1,1] = True
        z = preserve(a,b)
        self.assertEqual(tuple(z),MODES)
        self.assertEqual(z["detached"].sum(),5)
        self.assertEqual(z["small"].sum(),104)
        np.testing.assert_array_equal(z["bounded"],z["detached"])
        np.testing.assert_array_equal(z["small_bounded"],a)
        self.assertFalse(z["detached"][0,0])

    def test_eight_connected_and_threshold(self):
        a,b = self.old,self.new
        a[:10,:10] = True
        a[10,10] = True
        a[80:,80:85] = True
        b[60,60] = True
        for v in list(preserve(a,b).values())[1:]:
            self.assertFalse(v[10,10])
            self.assertTrue(v[98,84])
            self.assertEqual(v.sum(),101)

    def test_overflow_restores_original(self):
        a,b = self.old,self.new
        a[10:12,10:12] = True
        b[80,80] = True
        z = preserve(a,b)
        self.assertEqual(z["detached"].sum(),5)
        np.testing.assert_array_equal(z["bounded"],a)
        np.testing.assert_array_equal(z["small_bounded"],a)
        self.assertEqual((a.sum(),b.sum()),(4,1))

    def test_matched_area_without_overflow(self):
        a,b = self.old,self.new
        a[10:12,10:12] = True
        a[30:32,30:32] = True
        b[10:12,11:13] = True
        z = preserve(a,b)
        self.assertEqual(z["bounded"].sum(),8)
        self.assertTrue(z["bounded"][10,12])
        np.testing.assert_array_equal(z["small_bounded"],a)

    def test_invalid(self):
        self.old[1,1] = True
        for invalid in (self.new,~self.old,self.old.astype(np.uint8),self.old[:2],self.old[0]):
            with self.assertRaises(ValueError):
                preserve(self.old,invalid)

    def test_monotone_unbounded(self):
        rng = np.random.default_rng(134)
        for h in (512,1024):
            a,b = rng.random((2,h,h))
            a,b = a<.01,b<.005
            z = preserve(a,b)
            self.assertFalse((b&~z["detached"]).any())
            self.assertFalse((z["detached"]&~z["small"]).any())
            for k in ("bounded","small_bounded"):
                self.assertLessEqual(z[k].sum(),a.sum())


class Report(unittest.TestCase):
    def test_keep_count_and_contrast(self):
        from scripts import island_report as report
        cfg = dict(matched="bounded - shrink", n=22248, code={report.MAIN: "frozen"})
        values = dict(matched=1511, active=5134)
        result = report.assemble("plan", cfg, values, {report.MAIN:report.REPAIRED})
        self.assertEqual(result["matched"], "bounded - shrink")
        self.assertEqual(result["match_pairs"], 1511)
        self.assertEqual(values["matched"], 1511)
        self.assertEqual(result["code"], cfg["code"])
        self.assertEqual(result["reporter"][report.MAIN], report.REPAIRED)
        with self.assertRaises(ValueError):
            report.assemble("plan", cfg, dict(matched="1511"), cfg["code"])

    def test_only_report_can_change(self):
        from scripts import island_report as r
        saved = dict(threshold=.5, code={r.MAIN:"old", "other":"fixed"})
        current = dict(threshold=.5, code={r.MAIN:r.REPAIRED, "other":"fixed"})
        r.verify_plan("prepare", "new", current, current)
        r.verify_plan("check", r.FROZEN, saved, current)
        self.assertEqual(r.checksum(r.Path(r.MAIN)), r.REPAIRED)
        for action, key, cfg in (("0",r.FROZEN,current), ("score","different",current),
                ("score",r.FROZEN,{**current,"threshold":.51}),
                ("check",r.FROZEN,{"threshold":.5,"code":{r.MAIN:"other","other":"fixed"}})):
            with self.assertRaises(ValueError):
                r.verify_plan(action,key,saved,cfg)
