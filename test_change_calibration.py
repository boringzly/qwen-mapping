import unittest
from unittest.mock import patch

from scripts import change_calibration as study


class ChangeCalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bands = [0]*7200+[1]*1440+[2]*2760+[3]*1800
        cls.groups = {
            k: [dict(row=dict(group=(k,i), dataset="cd", split="train", size=[512,512]),
                     hashes=[(k,i,"a"),(k,i,"b")], band=b) for i,b in enumerate(bands)]
            for k in study.MODES
        }

    def test_disjoint(self):
        study.check_split(self.groups,{("held",0)})
        with self.assertRaises(ValueError):
            study.check_split(self.groups,{("fresh",1)})
        a, b = (self.groups[k][0] for k in study.MODES)
        with patch.dict(b, hashes=[a["hashes"][1],b["hashes"][1]]):
            with self.assertRaises(ValueError):
                study.check_split(self.groups,set())
        for changes in (dict(group=a["row"]["group"]),dict(split="val"),dict(size=[1024,1024])):
            with patch.dict(b["row"],changes):
                with self.assertRaises(ValueError):
                    study.check_split(self.groups,set())

    def test_full_coverage(self):
        for n, step in ((13200,64),(22248,16)):
            codes, cases = set(), []
            for i in range(study.PARTS):
                for code, idx in study.blocks(i,n,step):
                    self.assertNotIn(code,codes)
                    codes.add(code)
                    cases.extend(idx)
            self.assertEqual(sorted(cases),list(range(n)))

    def test_reject_evaluation_records_before_read(self):
        with self.assertRaises(ValueError):
            study.extract(dict(row=dict(split="val",task="change")),None,0)
