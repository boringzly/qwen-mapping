from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from qwen_rs.land_guidance import build_supervision
from scripts import land_transfer as new, map_joint as old


class LandTransferTests(TestCase):
    def test_semantic_controls(self):
        self.assertEqual(len(old.JOBS),22)
        self.assertEqual(len(new.JOBS),4)
        self.assertFalse(set(old.JOBS.values()) & set(new.JOBS.values()))
        for name, (base,mode,weight,_) in new.JOBS.items():
            self.assertEqual(base,"adapt_query")
            self.assertIn(mode,("land","land_sam"))
            for ckpt in (None,Path("runs/x/checkpoint-500")):
                expected=old.args("q_land",ckpt)
                for flag,val in (("--out",new.ROOT/name),("--map-teacher",mode),("--map-weight",weight)):
                    expected[expected.index(flag)+1]=str(val)
                self.assertEqual(new.args(name,ckpt),expected)

    def test_teacher_keys(self):
        def mock_source(key,tiles):
            return SimpleNamespace(index={key:dict.fromkeys(tiles)},meta=dict(artifacts={key:key}))
        with patch("qwen_rs.land_guidance.MapSupervision",
                   side_effect=[mock_source("land",["a","b"]),mock_source("teacher",["a"])]) as load:
            result=build_supervision(None,"land_sam","split",.3)
            self.assertEqual(set(result.index),{"land","teacher"})
            self.assertEqual(result.meta,dict(mode="land_sam",artifacts={"land":"land","teacher":"teacher"}))
            self.assertEqual([c.args[1] for c in load.call_args_list],["land","sam"])
        with patch("qwen_rs.land_guidance.MapSupervision",
                   side_effect=[mock_source("land",["a"]),mock_source("teacher",["b"])]):
            with self.assertRaises(ValueError):
                build_supervision(None,"land_sam","split",.3)
