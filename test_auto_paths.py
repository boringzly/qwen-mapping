import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import expert_predict as router


class AutoPaths(unittest.TestCase):
    def test_calls_independent_expert(self):
        inp = {"native":[torch.zeros(3,512,512,dtype=torch.uint8)]}
        with patch("scripts.path_land_predict.predict",return_value={"selected":"a"}) as call:
            info = router.experts({"task":"segment"},inp,"提取温室",None,"auto-paths")
            self.assertEqual(info["selected"],"a")
            self.assertEqual(call.call_args.args[1],7)
            self.assertEqual(call.call_args.args[0].shape,(512,512,3))
            self.assertEqual(call.call_args.args[0].dtype,np.uint8)

    def test_preserve_previous(self):
        with patch("scripts.code_predict.predict",return_value={"selected":"old"}) as call:
            x = {"native":[torch.zeros(3,512,512)]}
            info = router.experts({"task":"segment"},x,"提取草地",None,"auto-compact")
            self.assertEqual(info["selected"],"old")
            call.assert_called_once()

    def test_compact_change(self):
        with patch("scripts.compact_change_predict.predict",return_value={"selected":"test"}) as call:
            x = {"native":[torch.zeros(3,512,512)]*2}
            info = router.experts({"task":"change"},x,"检测两期影像的变化区域",None,"auto-paths")
            self.assertEqual(info["selected"],"test")
            call.assert_called_once()

    def test_fallback(self):
        for text,side in (("除了道路以外",512),("提取水体",256),("提取林地和草地",512)):
            info=router.experts({"task":"segment"},{"native":[torch.zeros(3,side,side)]},text,None,"auto-paths")
            self.assertEqual((info["selected"],info["route"]),("mask.png","unsupported"))
        self.assertEqual(router.experts({"task":"detect"},{},"风机",None,"auto-paths")["selected"],"boxes")
