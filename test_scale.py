import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import scale, zoom
from scripts.atlas_report import read_job
from scripts.branch_probe import flips


class ScaleTests(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(scale.STEPS*4,37000-scale.PAIRS_TRAIN)
        self.assertCountEqual([n for lane in scale.LANES for n in lane],scale.JOBS)
        self.assertEqual(len(scale.PAIRS),len(set(scale.PAIRS)))
        self.assertEqual(len(scale.DIGEST),64)
        for name in scale.JOBS:
            cmd = scale.args(name)
            self.assertEqual(cmd[cmd.index("--data")+1],str(scale.DATA))
            self.assertEqual(cmd[cmd.index("--init-from")+1],str(zoom.PARENT))
            self.assertEqual(cmd[cmd.index("--seed")+1],"42")
            self.assertNotIn("--mask-flow",cmd)
            self.assertEqual("--semantic-bridge" in cmd,name=="adapt_query")
            resume = scale.args(name,Path("checkpoint-500"))
            self.assertNotIn("--init-from",resume)
            self.assertEqual(resume[resume.index("--resume")+1],"checkpoint-500")

    def test_interventions(self):
        def without_output(name):
            cmd = scale.args(name)
            idx = cmd.index("--out")
            return cmd[:idx]+cmd[idx+2:]
        first = without_output("expanded")
        first.remove("--balance-sources")
        self.assertEqual(first,without_output("uniform"))
        for flag,value in (("--lr","5e-5"),("--vision-lr","1.5e-6")):
            first[first.index(flag)+1] = value
        self.assertEqual(first,without_output("adapt"))
        self.assertEqual(first+["--query-decoder","0.25","--semantic-bridge","0.2"],
                         without_output("adapt_query"))

    def test_live_budget(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(scale,"ROOT",Path(tmp)):
            self.assertEqual(read_job("adapt",{},study=scale)["total"],6792)
            (scale.ROOT/"adapt").mkdir()
            (scale.ROOT/"adapt"/"logging.jsonl").write_text(json.dumps({"global_step/max_steps":"4096/6792"}))
            self.assertEqual(read_job("adapt",{},study=scale)["step"],4096)

    def test_probe_flips(self):
        counts=flips(torch.tensor([-1.,0.,1.,-1.]),torch.tensor([0.,-1.,1.,1.]),
                     torch.tensor([True,True,True,False]))
        self.assertEqual(counts,dict(samples=1,pixels=3,before=2,after=2,added=1,removed=1,abs_logit=2.))

    def test_wait_for_previous_and_pause(self):
        script = Path("scripts/run_detail.sh")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"logs").mkdir()
            (root/script).parent.mkdir()
            (root/script).write_bytes(script.read_bytes())
            runner=root/"scripts/atlas_container.sh"
            runner.write_text('[[ "$*" = *"scripts.scale lane 0"* ]] || exit 1\necho adapt expanded\n')
            runs=root/"work/runs"
            current=runs/"scale-v1"
            current.mkdir(parents=True)
            (current/"ready.json").write_text("{}")
            for name in ("atlas","zoom","detail","rescue","balance","cascade","query"):
                old=runs/(name+"-v1")
                old.mkdir()
                if name!="query":
                    (old/"lane0.finished").touch()
            (old/"lane0.state").write_text("incomplete")
            for state,code in (("blocked",4),("paused",75)):
                if state=="paused":
                    (old/"stop").touch()
                proc=subprocess.run(["bash",str(script), "0","scale"],cwd=root,timeout=8)
                self.assertEqual(proc.returncode,code)
                self.assertEqual((current/"lane0.state").read_text().strip(),state)
                self.assertFalse((current/"adapt.state").exists())
