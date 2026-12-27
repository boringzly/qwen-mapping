from io import BytesIO
import math
import unittest

import torch

from qwen_rs.land_context import area_loss, summarize
from scripts.land_context import initialize, load_state


class RegionTest(unittest.TestCase):
    def test_area_tracks_partial_label_mass(self):
        h = torch.zeros(1, 11, 8, 8)
        h[0, 1, 0, 0] = .25
        h[0, 7, 7, 7] = 1
        local = torch.zeros(1, 11, 4, 4)
        local[0, 1, 0, 0] = math.log(10)
        local[0, 7, 3, 3] = math.log(40)
        global_ = torch.zeros(1, 11, 1, 1)
        expected = (math.log(2)*.2 + math.log(1.25)*.8 + math.log(11)) / 2
        self.assertAlmostEqual(float(area_loss([local, global_],h)), expected, places=6)

    def test_ignore_unlabelled(self):
        h = torch.zeros(2, 11, 8, 8)
        estimates = [torch.randn(2, 11, n, n, requires_grad=True) for n in (4, 1)]
        loss = area_loss(estimates,h)
        self.assertEqual(float(loss.detach()),0.)
        loss.backward()
        for x in estimates:
            self.assertEqual(float(x.grad.abs().sum()),0.)

    def test_no_neighbouring_tile_or_region_leakage(self):
        grid = torch.zeros(2, 3, 32, 32)
        grid[0, 1, 7, 7] = 64
        self.assertIs(summarize(grid, 1, False), grid)
        out = summarize(grid, 4, True)
        self.assertEqual(float(out[0, 1, 0, 0]),1.)
        self.assertEqual(float(out.sum()),1.)
        tile = summarize(grid, 1, True)
        self.assertEqual(float(tile[1].sum()),0.)
        self.assertEqual(float(tile[0].sum()),1/16)

    def test_dimensions_checked(self):
        with self.assertRaises(ValueError):
            area_loss([],torch.zeros(1, 11, 7, 7))
        with self.assertRaises(ValueError):
            area_loss([torch.zeros(1, 11, 1, 1)],torch.zeros(1, 11, 8, 8))

    def test_identical_init_and_control(self):
        models,_ = initialize()
        frozen = torch.randn(1,11,256,256)
        q = torch.randn(1,2048,32,32)
        s = torch.randn(1,512,64,64)
        z = torch.randn(1,32,64,64)
        with torch.no_grad():
            for name,m in models.items():
                torch.testing.assert_close(m.state_dict(),models["cell_only"].state_dict(),atol=0,rtol=0)
                pred,regions = m.eval()(frozen,q,s,z)
                self.assertTrue(torch.equal(pred,frozen))
                self.assertEqual([v.shape[-1] for v in regions], [32,32] if name=="cell_only" else [4,1])
            with self.assertRaises(ValueError):
                models["cell_only"](frozen, q, s, z[:,:,:32])

    def test_restore_bound_to_current_models(self):
        nets, opts = initialize()
        for k,m in nets.items():
            for p in m.parameters():
                p.grad = torch.ones_like(p)
            opts[k].step()
        checkpoint = BytesIO()
        torch.save(dict(plan="plan",cache="cache",epoch=1,steps=1,
                        models={k:m.state_dict() for k,m in nets.items()},
                        opts={k:o.state_dict() for k,o in opts.items()}), checkpoint)
        checkpoint.seek(0)
        fresh, optim = initialize()
        self.assertEqual(load_state(checkpoint,fresh,optim,"plan","cache"), (1,1))
        checkpoint.seek(0)
        fresh.pop("region_area")
        with self.assertRaises(ValueError):
            load_state(checkpoint,fresh,optim,"plan","cache")

    def test_area_supervision_has_independent_gradient(self):
        models,_ = initialize()
        model = models["region_area"]
        frozen = torch.randn(1,11,256,256)
        _,areas = model(frozen,torch.randn(1,2048,32,32),torch.randn(1,512,64,64),torch.randn(1,32,64,64))
        h = torch.zeros_like(frozen)
        h[:,2] = 1
        area_loss(areas,h).backward()
        self.assertIsNone(model.fuse[-1].weight.grad)
        for layer in model.readouts:
            self.assertGreater(float(layer.weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.project[1].weight.grad.abs().sum()),0.)


if __name__ == "__main__":
    unittest.main()
