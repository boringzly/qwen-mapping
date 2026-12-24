"""Exercise the phase-boundary scheduler with isolated file locks and fake GPUs."""
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from scripts import detail, rescue


@unittest.skipUnless(os.name=="posix" and shutil.which("flock"),"Linux scheduler")
class RescuePriority(unittest.TestCase):
    def test_independent_transfer_and_resume(self):
        import fcntl
        script=Path(__file__).resolve().parent/"scripts/prioritize_rescue.sh"
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root=Path(tmp)
            prev, nxt = (root/"work"/p for p in (detail.ROOT, rescue.ROOT))
            logs=root/"logs"
            code=root/"scripts"
            for folder in (prev,nxt,logs,code):
                folder.mkdir(parents=True)
            gpu=root/"nvidia-smi"
            gpu.write_text("#!/bin/sh\necho 0\n")
            gpu.chmod(0o700)
            runner=code/"atlas_container.sh"
            runner.write_text("""set -eu
case "${*: -3}" in
  "scripts.detail lane 0") echo "%s";;
  "scripts.detail lane 1") echo "%s";;
  "scripts.rescue lane 0") echo "%s";;
  "scripts.rescue lane 1") echo "%s";;
  *) echo "${*: -3}" >>calls;;
esac
""" % tuple(" ".join(j) for j in (*detail.LANES,*rescue.LANES)))
            # Avoid CUDA shell startup hooks querying the physical cards in the fixture.
            env=dict(os.environ,DETAIL_CODE=tmp,RESCUE_CODE=tmp,PATH=tmp+":"+os.environ["PATH"],BASH_ENV="")
            args=dict(cwd=root,env=env,stdout=subprocess.DEVNULL)
            locks={}
            phases=("train","segment","change","legacy")
            for g,lane in enumerate(detail.LANES):
                for label in ("detail","rescue","refine","atlas"):
                    f=stack.enter_context((logs/f"{label}-{g}.lock").open("a"))
                    fcntl.flock(f,fcntl.LOCK_EX)
                    locks[g,label]=f
                (prev/f"lane{g}.state").write_text("running")
                (nxt/f"lane{g}.state").write_text("waiting")
                for i,n in enumerate(lane[:3]):
                    stage=4 if i<2 else 2+g
                    (prev/f"{n}.state").write_text("complete" if stage==4 else phases[stage])
                    for phase in phases[:stage]:
                        (prev/f"{n}.{phase}.done").touch()
            def wait_for(path):
                for _ in range(750):
                    if path.exists():
                        return
                    if proc.poll() is not None:
                        self.fail(f"Scheduler exited with {proc.returncode} before {path.name}")
                    time.sleep(.02)
                self.fail(f"Missing {path.name}")
            def release(g):
                for label in ("refine","atlas","detail"):
                    locks[g,label].close()
            # No live report is needed in this fixture.
            (prev/"RESULTS.md").write_text("fixture")
            (prev/"index.html").write_text('"detail": {"done": true, "rows": {"fusion":')
            arm=["bash",str(script),"--arm"]
            with subprocess.Popen(arm,**args) as proc:
                try:
                    wait_for(prev/"stop")
                    for g in (0,1):
                        locks[g,"rescue"].close()
                    (prev/"hires.legacy.done").touch()
                    release(1)
                    wait_for(prev/"lane1.finished")
                    self.assertTrue((prev/"stop").exists())
                    self.assertFalse((nxt/"lane1.finished").exists())
                    self.assertFalse((nxt/"proposal.state").exists())
                    (prev/"fusion77.change.done").touch()
                    release(0)
                    self.assertEqual(proc.wait(timeout=12),0)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
            expected=["scripts."+study+" "+job+" "+phase
                      for study,job in [*(("rescue",j) for j in rescue.LANES[1]),("detail","spatial"),
                                        *(("rescue",j) for j in rescue.LANES[0]),("detail","temporal")]
                      for phase in phases]
            expected.insert((len(rescue.LANES[1])+1)*len(phases),"scripts.detail fusion77 legacy")
            self.assertFalse((prev/"stop").exists())
            for g in (0,1):
                self.assertTrue((nxt/f"lane{g}.finished").exists())
            resume=["bash",str(script),"--resume"]
            subprocess.run(resume,**args,check=True,timeout=12)
            self.assertEqual((root/"calls").read_text().splitlines(),expected)
            (prev/"stop").write_text("operator")
            self.assertEqual(subprocess.run(resume,**args,timeout=5).returncode,75)
            self.assertEqual((prev/"stop").read_text(),"operator")
