import copy
from unittest import TestCase
from unittest.mock import patch

import torch

from qwen_rs.sam_land import SamLandDecoder, SamResidual, MODES
from scripts import land_sam_features as study


class SamFusionTests(TestCase):
    def setUp(self):
        torch.manual_seed(21)

    def test_equal_at_initialization(self):
        x = torch.randn(1,3,512,512)
        z = torch.randn(1,32,64,64)
        q = torch.randn(1,2048,32,32)
        s = torch.randn(1,512,64,64)
        original = study.parent.parent.Pyramid().eval()
        with torch.no_grad():
            expected = original(x,z,q)
            for mode in MODES:
                net = SamLandDecoder(copy.deepcopy(original),mode).eval()
                self.assertTrue(torch.equal(net(x,z,q,s),expected))
                with self.assertRaises(ValueError):
                    net(x,z,q,s[:,:,:32])

    def test_mode_isolation(self):
        for mode in MODES:
            branch = SamResidual(mode).eval()
            torch.nn.init.normal_(branch.project[-1].weight)
            s = torch.randn(1,512,8,8,requires_grad=True)
            branch(s).square().mean().backward()
            a,b = s.grad.chunk(2,dim=1)
            self.assertEqual(bool(a.abs().sum()),mode!="interactive")
            self.assertEqual(bool(b.abs().sum()),mode!="detector")

    def test_independent_feature_indexes(self):
        row = dict(images=["tile"],split="train",task="segment",dataset="land-cover-v2")
        q = {study.key(row):"qwen"}
        sam = {study.key(row):dict(sha="sam")}
        with patch.object(study.fusion,"parse",return_value=[0]*4550):
            dataset = study.Inputs([row]*9100,q,[0],sam)
        self.assertIs(dataset.features,q)
        self.assertIs(dataset.sam_features,sam)

    def test_training_guard(self):
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            study.train([dict(split="train")]*9099+[dict(split="val")],{})

    def test_reject_unknown_stream(self):
        with self.assertRaises(ValueError):
            SamResidual("missing")
