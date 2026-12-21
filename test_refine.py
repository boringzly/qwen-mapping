import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch

from qwen_rs.backbone import Tuning
from qwen_rs.runtime import build, open_checkpoint, save, warm_start
from qwen_rs.mask_training import local_change, land_sides
from scripts import refine, refine_report
from scripts.refine import PARENTS, ARMS, PREVIOUS, args


class RefineTests(unittest.TestCase):
    def test_planned_pause_precedes_gpu_and_training(self):
        with tempfile.TemporaryDirectory() as path, patch.object(refine,"ROOT",Path(path)):
            (Path(path)/"pause-full").touch()
            with self.assertRaises(SystemExit) as stop:
                refine.run("joint4-loss","train")
            self.assertEqual(stop.exception.code,75)
            self.assertTrue((Path(path)/"joint4-loss.paused").exists())
            self.assertFalse((Path(path)/"joint4-loss.plan.json").exists())
            for arm in ("loss","sides"):
                cmd = args("joint4-pilot_"+arm)
                self.assertEqual(cmd[cmd.index("--max-steps")+1],"160")

    @unittest.skipUnless(os.name=="posix" and all(shutil.which(k) for k in ("bash","flock","timeout")),
                         "Linux launcher")
    def test_cutoff_only_starts_short_jobs_when_time_permits(self):
        script = Path(__file__).parent.resolve()/"scripts/run_refine_cutoff.sh"
        for budget in (400,1500):
            with tempfile.TemporaryDirectory() as path:
                base = Path(path)
                root = base/"work/runs/refine-v1"
                root.mkdir(parents=True)
                (base/"logs").mkdir()
                (base/"tools").mkdir()
                fake = base/"tools/container"
                fake.write_text('#!/bin/bash\necho "$@" >> launches\n')
                fake.chmod(0o700)
                (root/"pause-full").write_text(str(int(time.time())+budget))
                (root/"joint4-control.legacy.done").touch()
                (root/"joint4-loss.paused").touch()
                subprocess.run(["bash",str(script),"0"],cwd=base,check=True,timeout=10)
                self.assertTrue((root/"cutoff0.finished").exists())
                self.assertEqual((root/"joint4-loss.state").read_text().strip(),"paused")
                if budget<660:
                    self.assertFalse((base/"launches").exists())
                    self.assertEqual((root/"joint4-pilot_loss.state").read_text().strip(),"deferred")
                else:
                    commands = (base/"launches").read_text().splitlines()
                    self.assertEqual([c.split()[-2:] for c in commands],
                                     [["joint4-pilot_"+a,p] for a in ("loss","sides") for p in ("train","panel")])

    def test_recovered_images_are_not_treated_as_perfect_masks(self):
        import numpy as np
        from scripts.refine_cases import quality
        gold = np.array([100,40,100,0])
        totals = np.array([10000,5000,1000,1000])
        counts = np.array([[[0,0,100],[8,0,92]],[[0,0,40],[20,0,20]],
                           [[0,0,100],[99,0,1]],[[0,0,0],[0,30,0]]])
        result = quality(counts,gold,totals)
        self.assertEqual(result["n"],2)
        self.assertEqual(result["recovered"],[2,1,1,1])

    def test_review_counts_are_cumulative_and_include_exact_thresholds(self):
        import numpy as np
        counts = np.array([[[v,0,100-v]] for v in (0,1,10,25,50,100)])
        levels = refine_report.overlap_levels(counts)
        result = refine_report.review_counts(levels,np.array([0,1,10,100]),np.full(4,10000),0)
        self.assertEqual(result,dict(overlap=[5,4,3,2],any_empty=3,medium_empty=2,large_empty=1))
        with self.assertRaisesRegex(ValueError,"Overlap requires positive pairs"):
            refine_report.overlap_levels(np.array([[[0,8,0]]]))

    def test_review_order_uses_area_only_and_never_queues_empty_predictions(self):
        import numpy as np
        counts = np.array([[0,10,0],[2,8,8],[0,0,90],[18,0,2],[1,0,9]])
        pos = counts[:,0]+counts[:,2]
        area = np.array([1000,1000,1000,1000,1000])
        n,results = refine_report.review_budget(counts,pos,area,(2,3,5))
        self.assertEqual(n,4)
        self.assertEqual(results["2"],dict(reviewed=2,small_hit=0,small_10=0,big_hit=1,empty=1))
        self.assertEqual(results["3"]["small_10"],1)
        self.assertEqual(results["5"],dict(reviewed=4,small_hit=2,small_10=2,big_hit=1,empty=1))

    def test_panel_requires_done_marker_digest_and_matching_weights(self):
        with tempfile.TemporaryDirectory() as path, patch.object(refine_report,"ROOT",Path(path)):
            root = Path(path)
            row = dict(sha256="checkpoint")
            name = "joint4-pilot_control"
            panel = root/(name+".panel.json")
            contents = dict.fromkeys(refine_report.COLUMNS,0)
            contents.update(panel=refine_report.PANEL,sha256="checkpoint")
            panel.write_text(json.dumps(contents))
            refine_report.panel_result(name,row)
            self.assertNotIn("miss",row)
            panel.with_suffix(".sha256").write_text(refine_report.checksum(panel))
            panel.with_suffix(".done").touch()
            with self.assertRaises(ValueError):
                refine_report.panel_result(name,dict(sha256="other"))
            refine_report.panel_result(name,row)
            self.assertEqual(row["state"],"complete")
            panel.write_text("{}")
            with self.assertRaises(ValueError):
                refine_report.panel_result(name,row)

    def test_independent_starts(self):
        for parent in PARENTS:
            commands = []
            for arm in ARMS:
                name = parent+"-"+arm
                cmd = args(name)
                self.assertEqual(cmd[cmd.index("--init-from")+1],str(PREVIOUS/parent/"final"))
                self.assertNotIn("--init-from",args(name,"checkpoint-500"))
                cmd[cmd.index("--out")+1] = "dest"
                commands.append(cmd)
            base,enhanced,loss,sides = commands
            self.assertEqual(enhanced,loss+["--mask-refine"])
            self.assertEqual(loss[:len(base)],base)
            self.assertEqual(sides,enhanced+["--land-sides",".3"])

    def test_signed_bands_do_not_penalize_misalignment_or_void(self):
        t = torch.zeros(1,1,32,32)
        t[...,16:] = 1
        t[...,0,15] = -1
        z = torch.zeros_like(t,requires_grad=True)
        land_sides(z,t).backward()
        g = z.grad[0,0]
        self.assertFalse(g[:7].any())
        self.assertTrue((g[16,10:14]>0).all())
        self.assertTrue((g[16,18:22]<0).all())
        self.assertFalse(g[16,14:18].any())
        self.assertFalse(g[16,:10].any())
        self.assertFalse(g[16,22:].any())
        self.assertAlmostEqual(float(g[g>0].sum()),.3,places=5)
        self.assertAlmostEqual(float(g[g<0].sum()),-.2,places=5)
        for value in (-1.,0.,1.):
            self.assertEqual(land_sides(z,torch.full_like(t,value)).item(),0.)
        thin = torch.zeros_like(t)
        thin[...,16] = 1
        self.assertEqual(land_sides(z,thin).item(),0.)

    def test_hit_and_background_gradients(self):
        gold = torch.zeros(1,1,32,32)
        gold[...,3,3] = 1
        gold[...,25,25] = -1
        z = torch.zeros_like(gold)
        z[...,3,4] = 9
        z[...,25,25] = 10
        z[...,18,18] = 5
        local_change(z.requires_grad_(),gold,.08,.015).backward()
        self.assertLess(z.grad[...,3,3].item(),0.)
        self.assertEqual(z.grad[...,3,4].item(),0.)
        self.assertEqual(z.grad[...,25,25].item(),0.)
        self.assertGreater(z.grad[...,18,18].item(),0.)
        for value in (-1.,1.):
            z.grad = None
            local_change(z,torch.full_like(gold,value),.08,.015).backward()
            self.assertFalse(z.grad.count_nonzero())
        self.assertGreater(local_change(z,gold*0,.08,.015).item(),0.)

    def test_warm_start_odd_pixels_and_paired_queries(self):
        torch.set_num_threads(2)
        with self.assertRaises(ValueError):
            Tuning(mask_refine=True)
        cpu = torch.device("cpu")
        for kind in ("tiny-dense","tiny-moe"):
            old = Tuning(native_fusion=True,adaptive_fusion=True)
            new = Tuning(native_fusion=True,adaptive_fusion=True,mask_refine=True)
            settings = dict(model=kind,smoke=True,tuning=asdict(old),size=64)
            updated = dict(settings,tuning=asdict(new))
            with tempfile.TemporaryDirectory() as path:
                before = build(kind,old,cpu).eval()
                save(before,path,settings)
                after = build(kind,new,cpu).eval()
                warm_start(after,path,updated)
                for task in ("segment","change","detect"):
                    n = 2 if task=="change" else 1
                    kw = dict(images=torch.randn(n,3,64,64),prompt="a",supervise=task,
                              native=torch.randint(256,(n,3,69,81),dtype=torch.uint8),
                              paired_prompt="b" if task=="segment" else None)
                    first,second = before(**kw),after(**kw)
                    torch.testing.assert_close(first["output"],second["output"],rtol=0,atol=0)
                    if task=="segment":
                        torch.testing.assert_close(first["paired"]["output"],second["paired"]["output"])
                    if task!="detect":
                        self.assertEqual(second["output"].shape[-2:],(69,81))
                        second["output"].mean().backward()
                        self.assertTrue(after.mask_refine.delta[task].weight.grad.count_nonzero())
                save(after,path,updated)
                self.assertIsNotNone(open_checkpoint(path,cpu)[0].mask_refine)
