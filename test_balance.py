import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import balance, rescue


class BalanceTests(unittest.TestCase):
    def test_one_change_at_a_time(self):
        self.assertCountEqual([n for lane in balance.LANES for n in lane],balance.JOBS)
        for name,(key,weight) in balance.JOBS.items():
            self.assertEqual(balance.ref(name),"fresh")
            for resume in (None,"checkpoint-250"):
                ctrl=rescue.args("rescue",resume)
                ctrl[ctrl.index("--out")+1]=str(balance.ROOT/name)
                idx=ctrl.index("--"+key.replace("_","-"))+1
                self.assertNotEqual(float(ctrl[idx]),weight)
                ctrl[idx]=str(weight)
                self.assertEqual(balance.args(name,resume),ctrl)
            with patch("scripts.atlas.verify_run") as check:
                balance.verified(name)
                self.assertEqual(check.call_args.args[5],{**rescue.WEIGHTS,key:weight})

    @unittest.skipUnless(os.name=="posix" and shutil.which("flock"),"Linux queue")
    def test_admission_completion_and_resume(self):
        script=Path(__file__).resolve().parent/"scripts/run_balance.sh"
        for scenario in ("cross","closed","busy","paused","resume"):
            with self.subTest(scenario), tempfile.TemporaryDirectory() as tmp:
                work=Path(tmp)
                logs=work/"logs"
                logs.mkdir()
                root=work/"work"/balance.ROOT
                for tag in ("rescue","detail","balance"):
                    folder=work/"work/runs"/(tag+"-v1")
                    folder.mkdir(parents=True)
                    if tag!="balance":
                        (folder/"lane1.state").write_text("complete")
                        (folder/"lane1.finished").touch()
                if scenario=="paused":
                    (root/"stop").touch()
                if scenario in ("closed","resume"):
                    (work/"late").touch()
                if scenario=="resume":
                    (root/"weak_neg.plan.json").write_text("preserved")
                    (root/"weak_neg.train.done").touch()
                shutil.copy(script,work/script.name)
                # Use a fake runner and clock. The first training step crosses the cutoff.
                (work/"atlas_container.sh").write_text("""if [[ ${*: -2} == "lane 1" ]]; then
  echo '100 weak_neg strong_local'
else
  echo "${*: -2}" >>calls
  touch late
fi
""")
                for cmd,body in (("date","if test -f late; then echo 100; else echo 99; fi"),
                                 ("nvidia-smi","echo "+("900" if scenario=="busy" else "0"))):
                    path=work/cmd
                    path.write_text("#!/bin/sh\n"+body+"\n")
                    path.chmod(0o700)
                run=lambda:subprocess.run(["bash",script.name,"1"],cwd=work,timeout=12,capture_output=True,
                                          env=dict(os.environ,BASH_ENV="",PATH=tmp+":"+os.environ["PATH"]))
                p=run()
                if scenario in ("paused","busy"):
                    self.assertEqual(p.returncode,75 if scenario=="paused" else 3)
                    self.assertFalse((work/"calls").exists())
                    self.assertFalse((root/"lane1.finished").exists())
                    continue
                self.assertEqual(p.returncode,0,p.stderr)
                self.assertTrue((root/"lane1.finished").exists())
                self.assertEqual((root/"strong_local.state").read_text().strip(),"deferred")
                self.assertFalse((root/"strong_local.train.done").exists())
                self.assertEqual(run().returncode,0)
                if scenario=="closed":
                    self.assertFalse((work/"calls").exists())
                else:
                    phases=["segment","change","legacy"]
                    if scenario!="resume":
                        phases.insert(0,"train")
                    self.assertEqual((work/"calls").read_text().splitlines(),["weak_neg "+p for p in phases])
