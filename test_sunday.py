"""No private data, live GPU, mounted data, or downloaded model required."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from qwen_rs.mask_training import augment, transform, boundary_dice, exclusion, change_tversky
from scripts import sunday_plan as plan, weekend as wk, weekend_report as report
from scripts.sunday_changes import band
from scripts.sunday_data import COHORTS


class ExtendedTest(unittest.TestCase):
    def test_distinct_plans(self):
        self.assertEqual(len(wk.ALL_JOBS),40)
        self.assertEqual(len(plan.RESERVE),8)
        self.assertEqual(plan.SCALES,{name:len(rows) for name,rows in COHORTS.items()})
        for name,(variant,seed,flags,_) in plan.EXTRA.items():
            cmd = wk.args(name)
            self.assertEqual(cmd.count("--change-pos-weight"),1)
            self.assertEqual(cmd[cmd.index("--change-pos-weight")+1],"4" if name.startswith("weight") else "8")
            self.assertEqual(cmd[cmd.index("--init-from")+1],str(wk.PARENT/"final"))
            self.assertIn(plan.REFERENCE[name],set(wk.ALL_JOBS)|{"B"})
            self.assertEqual(cmd[cmd.index("--seed")+1],str(seed))
            self.assertEqual(wk.steps(variant),2767*plan.SCALES.get(variant,1))
            self.assertNotIn("--init-from",wk.args(name,"checkpoint-500"))
        self.assertEqual(COHORTS["small4"][0],COHORTS["full4"][0])
        self.assertEqual([band(dict(pixels=i,size=[100,100])) for i in (0,1,10,11,100,101)],
                         [0,1,1,2,2,3])

    def test_land_geometry_identical_at_both_resolutions(self):
        target = torch.arange(15).view(1,1,3,5)
        self.assertEqual(len({tuple(transform(target,i).reshape(-1).tolist()) for i in range(8)}),8)
        sample = dict(source="land-cover-v2",task="segment",size=(5,3),id="test",images=target,
                      target=target,native=target,paired_target=target+1,nir=target)
        for i in range(12):
            r = augment(sample,dict(seed=i,land_d4=True))
            self.assertEqual(tuple(reversed(r["target"].shape[-2:])),r["size"])
            for key in ("images","native","nir"):
                self.assertTrue(torch.equal(r[key],r["target"]))
            self.assertTrue(torch.equal(r["paired_target"],r["target"]+1))
        self.assertIs(augment(sample,{}),sample)
        d = dict(sample,task="detect")
        self.assertIs(augment(d,dict(land_d4=True,date_jitter=True)),d)

    def test_date_perturbation(self):
        native = torch.full((2,3,5,7),128,dtype=torch.uint8)
        s = dict(id="t",task="change",source="cd",native=native,images=native.float()/127.5-1,
                 target=torch.zeros(1,1,5,7))
        seen = set()
        for seed in range(24):
            a = augment(s,dict(seed=seed,date_jitter=True))
            seen.add(int((a["native"]!=native).flatten(1).any(1).sum()))
            self.assertIs(s["target"],a["target"])
            torch.testing.assert_close(a["images"],a["native"].float()/127.5-1)
        self.assertEqual(seen,{0,1})
        self.assertTrue((native==128).all())

    def test_extra_masks_and_ignore(self):
        t = torch.zeros(1,1,12,12)
        t[...,3:7,3:7]=1
        t[...,0,:]=-1
        good = torch.where(t==1,8.,-8.)
        for fn in (boundary_dice,change_tversky):
            bad = torch.zeros_like(t,requires_grad=True)
            self.assertLess(fn(good,t).item(),fn(bad,t).item())
            self.assertEqual(fn(good,t.clamp_max(0)).item(),0)
            fn(bad,t).backward()
            self.assertTrue(bad.grad.isfinite().all())
            self.assertFalse(bad.grad[...,0,:].any())
        a,b = torch.zeros_like(t,requires_grad=True),torch.zeros_like(t,requires_grad=True)
        other = t.flip(-1)
        exclusion(a,b,t,other).backward()
        self.assertTrue(torch.equal(a.grad>0,(t==0)&(other>0)))
        self.assertTrue(torch.equal(b.grad>0,(other==0)&(t>0)))

    def test_watch_until_both_lanes_end(self):
        with TemporaryDirectory() as d,patch.object(report,"ROOT",Path(d)):
            root=Path(d)
            for k in (0,1):
                (root/f"sunday{k}.queue").touch()
                (root/f"lane{k}.finished").touch()
            s=report.snapshot({})
            self.assertFalse(s["finished"])
            self.assertEqual(s["rows"]["full4"]["total"],11068)
            self.assertEqual(len(s["rows"]),40)
            for k in (0,1):
                (root/f"sunday{k}.finished").touch()
            self.assertTrue(report.snapshot({})["finished"])
            self.assertFalse(report.snapshot({})["done"])

    @unittest.skipUnless(os.name=="posix" and shutil.which("flock"),"Requires the Linux container")
    def test_shell_handoff_no_gpu_and_cutoff(self):
        script = Path(__file__).resolve().parent/"scripts/run_sunday.sh"
        for date,run in (("2000-01-02",False),("2099-01-02",True)):
            with TemporaryDirectory() as d:
                root = Path(d)
                runs = root/"work/runs/weekend-v1"
                runs.mkdir(parents=True)
                (root/"logs").mkdir()
                folder = root/"tools"
                folder.mkdir()
                stubs={"nvidia-smi":'case "$*" in *memory.free*) echo 24000;; esac',
                       "container":'echo "$*" >> phases',
                       "df":'echo "test 0 0 100000000"'}
                for name,content in stubs.items():
                    path=folder/name
                    path.write_text("#!/bin/sh\n"+content+"\n")
                    path.chmod(0o700)
                # The training image normally calls nvidia-smi at non-interactive shell startup.
                env=dict(os.environ,PATH=str(folder)+":"+os.environ["PATH"],SUNDAY_END=date,BASH_ENV="")
                names=[p[0][0] for p in plan.ROWS]
                (runs/"sunday0.queue").write_text("".join(f"{n} {wk.steps(plan.EXTRA[n][0])} 0\n" for n in names))
                (runs/"sunday.json").write_text("{}")
                def launch():
                    return subprocess.run(["bash",str(script),"0"],cwd=d,env=env,capture_output=True,timeout=10)
                self.assertEqual(launch().returncode,4)
                self.assertFalse((root/"phases").exists())
                (runs/"lane0.finished").touch()
                proc=launch()
                self.assertEqual(proc.returncode,0,proc.stderr)
                self.assertEqual(launch().returncode,0)
                self.assertTrue((runs/"sunday0.finished").exists())
                states={(runs/(n+".state")).read_text().strip() for n in names}
                self.assertEqual(states,{"complete" if run else "deferred"})
                if run:
                    calls=(root/"phases").read_text().splitlines()
                    self.assertEqual(len(calls),52)
                    self.assertTrue(calls[0].endswith("fresh2 train") and calls[-1].endswith("excludeB legacy"))
                else:
                    self.assertFalse((root/"phases").exists())
