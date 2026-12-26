import unittest

import numpy as np
import torch

from scripts import flux_guidance as guidance, flux_guidance_trial as study
from scripts.map_data import paint


class GuidanceTest(unittest.TestCase):
    def test_same_roles_swapped(self):
        self.assertIn("Image 2 is a satellite photograph",guidance.PROMPT)
        self.assertIn("Image 1 is a draft semantic map",guidance.PROMPT)
        self.assertIn("boundaries with Image 2",guidance.PROMPT)
        self.assertIn("regions of Image 1",guidance.PROMPT)

    def test_flow_interpolation(self):
        cur = torch.tensor([0.,4.],dtype=torch.bfloat16)
        ref = torch.tensor([8.,0.],dtype=cur.dtype)
        noise = torch.tensor([0.,8.],dtype=cur.dtype)
        obs = guidance.anchor_step(cur,ref,noise,.25)
        self.assertEqual(obs.tolist(),[3.,3.])
        self.assertEqual(cur.tolist(),[0.,4.])
        self.assertEqual(obs.dtype,cur.dtype)
        for s in (0.,1.,float("nan")):
            with self.assertRaises(ValueError):
                guidance.anchor_step(cur,ref,noise,s)
        with self.assertRaises(ValueError):
            guidance.anchor_step(cur,ref,noise[:1],.25)

    def test_guard_requires_local_evidence(self):
        edge = np.full((6,8),1,np.uint8)
        local = edge.copy()
        local[:2] = 2
        code = np.full_like(edge,3)
        code[0] = 2
        controls = {k:edge for k in study.CONTROLS}
        controls["local"] = local
        images = {k:paint(code) for k in guidance.ARMS}
        images["anchored"][0,1] = [32,32,69]
        results,near = study.variants(controls,images)
        self.assertFalse(near["anchored"][0,1])
        self.assertEqual(len(results),11)
        self.assertEqual(results["anchored_guard"][0,1],1)
        self.assertEqual(results["first_guard"][0,1],2)
        self.assertEqual((results["anchored_guard"]==2).sum(),7)
        np.testing.assert_array_equal(results["rotated"],edge)
        for k in guidance.ARMS:
            edited = results[k+"_guard"]
            self.assertTrue(((edited==edge)|(edited==local)).all())

    def test_native_input(self):
        rgb = np.zeros((512,512,3),np.uint8)
        pred = np.zeros((512,512),np.uint8)
        guidance.check(rgb,pred)
        with self.assertRaises(ValueError):
            guidance.check(rgb[1:],pred)
        with self.assertRaises(ValueError):
            guidance.check(rgb,pred+11)
