import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import atlas, atlas_report, zoom


class PriorityTests(unittest.TestCase):
    def test_controls_are_independent_and_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            z, a = Path(tmp)/"zoom", Path(tmp)/"atlas"
            z.mkdir()
            a.mkdir()
            with patch.object(zoom,"ROOT",z), patch.object(atlas,"ROOT",a), \
                    patch.object(zoom,"verified",return_value={"sha256":"ok"}), \
                    patch("scripts.refine_report.get_phase") as check:
                (a/"ready.json").write_text(json.dumps(atlas.expected()))
                for name in ("fresh","fresh77"):
                    (z/name).mkdir()
                    (z/name/"checked.json").write_text('{"sha256":"ok"}')
                    (z/f"{name}.state").write_text("complete")
                    for phase in zoom.PHASES:
                        if (name,phase)!=("fresh77","legacy"):
                            (z/f"{name}.{phase}.done").touch()
                atlas.gate("decoder")
                self.assertEqual(check.call_count,3)
                with self.assertRaisesRegex(ValueError,"Incomplete control"):
                    atlas.gate("joint77")
                (z/"fresh77.legacy.done").touch()
                atlas.gate("joint77")
                (z/"fresh"/"checked.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"checkpoint"):
                    atlas.gate("semantic")

    def test_a_scores_before_b_and_reserved_gallery_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"fresh").mkdir()
            (root/"fresh"/"checked.json").write_text('{"sha256":"ok"}')
            (root/"ready.json").write_text(json.dumps(atlas.expected()))
            row=dict(state="complete",sha256="ok",cd=0.3)
            previous={"rows":{"fresh":row,"fresh77":{"state":"queued"}}}
            with patch.object(zoom,"ROOT",root),patch.object(atlas_report,"ROOT",root), \
                    patch.object(atlas_report,"get_phase",return_value={"cd":0.3}), \
                    patch.object(atlas_report,"load",return_value={}), \
                    patch.object(atlas_report,"read_job",side_effect=lambda n,c:row if n=="decoder" else {}), \
                    patch.object(atlas_report,"comparisons",return_value=dict(
                        detail={"fresh":{},"decoder":{}},delta={},gallery="ok")) as compare:
                snap=atlas_report.snapshot({},previous)
                self.assertNotIn("fresh77",compare.call_args.args[0])
                self.assertIsNone(snap["detail"]["fresh77"])
                self.assertEqual(len(snap["detail"])-2,1)
                self.assertFalse(snap["done"])

    @unittest.skipUnless(shutil.which("flock"),"Linux queue test")
    def test_inflight_transfer_and_resume(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            z,a=(root/"work/runs"/f"{study}-v1" for study in ("zoom","atlas"))
            for path in (root/"logs",root/"scripts",root/"tools",a,z):
                path.mkdir(parents=True)
            launcher=shutil.copy("scripts/run_priority.sh",root/"scripts")
            plan="\n".join(" ".join(lane) for lane in atlas.priority_plan())
            fake='''#!/usr/bin/env bash
set -eu
if [[ ${!#} == priority-plan ]]; then cat plan; exit; fi
name=${@: -2:1}
phase=${!#}
if [[ $name == joint77 && ! -f work/runs/zoom-v1/fresh77.legacy.done ]]; then exit 1; fi
echo "$name $phase" >> calls
'''
            (root/"plan").write_text(plan+"\n")
            for file in (root/"scripts/atlas_container.sh",root/"tools/container"):
                file.write_text(fake)
                file.chmod(0o700)
            (a/"ready.json").write_text("{}")
            (z/"data.ready").write_text("{}")
            for k in atlas.INITIAL:
                (z/f"{k}.state").write_text("complete")
                (z/f"{k}.legacy.done").touch()
            owners=[]
            for i,k in enumerate(("both","guard")):
                (a/f"lane{i}.state").write_text("waiting")
                (z/f"{k}.state").write_text("train")
                fd=(root/f"logs/refine-{i}.lock").open("w")
                fcntl.flock(fd,fcntl.LOCK_EX)
                owners.append(fd)
            def wait_for(p):
                until=time.monotonic()+10
                while not p.is_file() and time.monotonic()<until:
                    time.sleep(0.03)
                self.assertTrue(p.is_file(),str(p))
            with subprocess.Popen(["bash",launcher,"--arm"],cwd=root) as proc:
                try:
                    wait_for(z/"stop")
                    for i,k in ((1,"guard"),(0,"both")):
                        (z/f"{k}.train.done").touch()
                        (z/f"{k}.state").write_text("paused")
                        owners[i].close()
                        wait_for(z/f"{k}.segment.done")
                    self.assertEqual(proc.wait(timeout=15),0)
                finally:
                    for fd in owners:
                        fd.close()
                    if proc.poll() is None:
                        proc.terminate()
            self.assertFalse((z/"stop").exists())
            for d in (z,a):
                self.assertTrue(all((d/f"lane{i}.finished").exists() for i in (0,1)))
            expected=[f"{n} {p}" for lane in atlas.PRIORITY for n in lane for p in zoom.PHASES
                      if not (n in ("both","guard") and p=="train")]
            subprocess.run(["bash",launcher,"--resume"],cwd=root,timeout=10,check=True)
            self.assertCountEqual((root/"calls").read_text().splitlines(),expected)
            (z/"stop").write_text("operator")
            result=subprocess.run(["bash",launcher,"--resume"],cwd=root,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual((z/"stop").read_text(),"operator")
