import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from qwen_rs.mask_training import augment, empty_guard, extra_loss, zoom
from scripts import zoom as study
from scripts import zoom_report
from scripts import coverage_report
from scripts.zoom_data import draw


def sample():
    t = torch.zeros(1,1,64,112)
    t[:,:,4:11,86:96] = 1
    t[:,:,:2] = -1
    native = (t>0).byte().expand(1,3,64,112)*255
    return dict(id="crop",task="segment",source="land-cover-v2",size=(112,64),
                target=t,paired_target=torch.where(t<0,t,1-t),images=native.float()/127.5-1,
                native=native,nir=native[:,:1].float())


class ZoomTests(unittest.TestCase):
    def test_land_crop_preserves_all_grids(self):
        x = sample()
        for score in (0,1):
            key = bytearray(32)
            key[5] = score
            y = zoom(x,key,True)
            self.assertEqual(x["size"],y["size"])
            self.assertTrue((y["target"]>0).any())
            ok = y["target"]>=0
            self.assertTrue(torch.equal(y["target"][ok],1-y["paired_target"][ok]))
            self.assertTrue(((y["target"]==-1)==(y["paired_target"]==-1)).all())
            self.assertTrue(torch.equal(y["images"]>0,y["native"]>=128))
            self.assertTrue(torch.equal(y["nir"]>=127.5,y["native"][:,:1]>=128))
            self.assertEqual(y["native"].dtype,torch.uint8)
            self.assertEqual(set(y["target"].unique().tolist())-{-1.,0.,1.},set())
        self.assertEqual((x["target"]>0).sum(),70)
        self.assertIs(zoom(x,bytes([255])*32,True),x)

    def test_two_date_alignment_and_small_anchor(self):
        x=sample()
        x.pop("paired_target")
        x.update(task="change",source="cd",native=x["native"].repeat(2,1,1,1),
                 images=torch.zeros(2,3,32,64))
        key=bytearray(32)
        key[5]=1
        y=zoom(x,key,False)
        self.assertTrue(torch.equal(y["native"][0],y["native"][1]))
        self.assertTrue(torch.equal(y["images"][0],y["images"][1]))
        self.assertEqual(y["images"].shape,x["images"].shape)
        self.assertTrue(torch.equal(y["native"][:1,:1]>127,y["target"]>0))
        self.assertGreater((y["target"]>0).sum(),70)
        x["target"].fill_(0)
        self.assertEqual(zoom(x,key,False)["target"].sum(),0)

    def test_only_opted_in_and_reproducible(self):
        x=sample()
        self.assertIs(augment(x,{"zoom_change":True}),x)
        config=dict(zoom_land=True,land_d4=True,seed=77)
        a,b=augment(x,config),augment(x,config)
        for k in ("target","paired_target","native","images"):
            self.assertTrue(torch.equal(a[k],b[k]))
        x["source"]="old"
        self.assertIs(augment(x,config),x)
        x["target"].fill_(-1)
        self.assertIs(zoom(x,bytes(32),True),x)

    def test_empty_guard(self):
        t=torch.zeros(1,1,32,32)
        z=torch.zeros_like(t)
        t[...,0,0]=-1
        z[...,0,0]=20
        z[...,5,5]=3
        z.requires_grad_()
        p=extra_loss({"output":z},dict(task="change",target=t),{"empty_guard":.04})
        self.assertAlmostEqual(p.item(),.04*torch.nn.functional.softplus(torch.tensor(3.)).item())
        p.backward()
        self.assertEqual(z.grad[...,0,0],0)
        self.assertGreater(z.grad[...,5,5],0)
        t[...,8,8]=1
        self.assertEqual(empty_guard(z,t),0)
        self.assertEqual(empty_guard(z,-torch.ones_like(t)),0)
        self.assertEqual(extra_loss({},dict(task="detect"),{"empty_guard":.04}),0)

    def test_draw_preserves_size_and_excludes_both_dates(self):
        slot=dict(size=[512,512],pixels=21)
        pool={((512,512),1):[dict(slot,hashes=h) for h in [("e","f"),("a","b"),("b","c"),("d","x")]]}
        blocked={"x"}
        a,b=draw([slot,slot],pool,blocked)
        self.assertEqual([a["hashes"],b["hashes"]],[("b","c"),("e","f")])
        with self.assertRaises(ValueError):
            draw([slot],pool,blocked)

    def test_schedule_has_no_duplicate_runs(self):
        lines=Path("scripts/run_zoom.sh").read_text().splitlines()
        lanes=[l.split("jobs=(")[1].split(")")[0].split() for l in lines if "jobs=(" in l]
        self.assertEqual(tuple(k for pair in zip(*lanes,strict=True) for k in pair),tuple(study.JOBS))
        self.assertEqual(len(study.JOBS),12)
        for a,b in study.PAIRS:
            self.assertEqual(study.parent(a),study.parent(b))
            self.assertEqual(study.JOBS[a][1],study.JOBS[b][1])
        for name in study.JOBS:
            cmd = study.args(name)
            self.assertEqual(cmd[cmd.index("--init-from")+1],str(study.parent(name)[0]))
            self.assertNotIn("--init-from",study.args(name,"checkpoint-250"))
            self.assertIn("--pair-queries",cmd)
            self.assertEqual(cmd[cmd.index("--seed")+1],str(study.JOBS[name][1]))

    def test_zoom_factorial(self):
        for a,b,suffix in (("fresh","land",["--zoom-land"]),("fresh","change",["--zoom-change"]),
                           ("both","combined",["--empty-guard","0.04"]),
                           ("change","guardcd",["--empty-guard","0.04"])):
            x,y=study.args(a),study.args(b)
            for cmd in (x,y):
                cmd[cmd.index("--out")+1]="same"
            self.assertEqual(x+suffix,y)

    def test_missed_cases_read_old_and_new_runs_from_separate_roots(self):
        previous={"rows":{k:{"sha256":k} for k in coverage_report.HISTORY}}
        row={"cd":0,"sha256":"fresh"}
        with patch.object(coverage_report,"get_phase",return_value={}), \
             patch.object(coverage_report,"FIELDS",()), \
             patch.object(coverage_report,"load_cases",return_value=(None,None,None)) as load, \
             patch.object(coverage_report,"hard_cases",return_value={}):
            coverage_report.diagnose({"fresh":row},previous,{},root=study.ROOT,arms=["fresh"])
            folders=load.call_args.kwargs["folders"]
            self.assertEqual(folders["fresh"],study.ROOT/"fresh")
            self.assertEqual(folders["joint4-control"],coverage_report.LAST/"joint4-control")
            self.assertEqual(folders["joint4"],coverage_report.PREVIOUS/"joint4")

    def test_only_verified_phases_appear(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(zoom_report,"ROOT",Path(tmp)):
            root=Path(tmp)
            (root/"local77").mkdir()
            (root/"local77/checked.json").write_text(json.dumps(dict(sha256="test")))
            (root/"local77.change.done").touch()
            self.assertNotIn("sha256",zoom_report.read_job({},"local77"))
            (root/"local77.train.done").touch()
            with patch.object(zoom_report,"verified",return_value=dict(sha256="test")), \
                 patch.object(zoom_report,"get_phase",return_value={}) as read:
                zoom_report.read_job({},"local77")
                read.assert_not_called()
                (root/"local77.segment.done").touch()
                zoom_report.read_job({},"local77")
                self.assertEqual([call.args[3] for call in read.call_args_list],["segment","change"])
