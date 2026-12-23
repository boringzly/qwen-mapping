import itertools
import json
import os
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from qwen_rs.backbone import Tuning
from qwen_rs.data import Instructions, model_inputs
from qwen_rs.joint import land_loss, support_loss
from qwen_rs.landcover import LABELS, remap
from qwen_rs.mask_training import augment, zoom as crop
from qwen_rs.runtime import build, save, open_checkpoint, warm_start
from scripts import atlas, zoom


def fixture(root):
    for split in ("train","val"):
        key=split+"-"
        a,b,m,c=[key+s+".png" for s in ("a","b","m","c")]
        label=np.zeros((64,64),np.uint8)
        label[:24,:40]=1
        label[40:,16:]=6
        label[:4]=255
        x=np.repeat(label[...,None],3,axis=-1)
        Image.fromarray(x).save(root/a)
        Image.fromarray(x[::-1]).save(root/b)
        Image.fromarray(label).save(root/m)
        Image.fromarray((label==6).astype(np.uint8)*255).save(root/c)
        cfg=dict(images=[a],size=[64,64],group=split,split=split)
        rows=[dict(cfg,id=key+str(i),dataset="land-cover-v2",foreground=i,class_ids=list(range(11)),
                   mask=m,query=LABELS[i],task="segment",instruction="提取"+LABELS[i],ignore_index=255)
              for i in (1,6)]
        rows.append(dict(cfg,id=key+"d",task="detect",boxes=[{"xyxy":[2,2,9,9]}],instruction="框出目标"))
        rows.append(dict(cfg,images=[a,b],id=key+"c",task="change",mask=c,foreground=255,instruction="检测变化"))
        (root/("instructions_"+split+".jsonl")).write_text("\n".join(map(json.dumps,rows)))


class AtlasTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        torch.set_num_threads(2)

    def test_raster_mapping_and_transforms(self):
        self.assertEqual(remap(np.array([0,1,11,14,25,24,27,19,30,255],np.uint8)).tolist(),
                         [0,1,2,4,3,7,9,6,0,255])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root)
            data=Instructions(root,"train",64,True)
            self.assertEqual(data.pair_queries(42),1)
            self.assertEqual(data.enable_land(),1)
            item=data[-1]
            self.assertNotIn("land_target",model_inputs(item,"cpu"))
            self.assertNotIn("land_target",data[0])
            for s in [item,crop(item,bytes(range(32)),True)] + [
                    augment(item,dict(seed=i,land_d4=True,zoom_land=True)) for i in range(30)]:
                for prefix in ("","paired_"):
                    fg=LABELS.index(s[prefix+"prompt"][2:])
                    dense=s["land_target"]
                    self.assertTrue(torch.equal(dense==fg,s[prefix+"target"]>0))
                    self.assertTrue(torch.equal(dense==255,s[prefix+"target"]<0))
            with self.assertRaises(ValueError):
                Instructions(root,"val",64,True).enable_land()
            data.items[0][0]["mask"]="different.png"
            with self.assertRaises(ValueError):
                data.enable_land()

    def test_stride_alignment_ignore_and_tiny_positive(self):
        t=torch.full((1,1,9,13),255,dtype=torch.uint8)
        z=torch.zeros(1,11,3,4,requires_grad=True)
        self.assertEqual(land_loss(z,t).item(),0.)
        t[...,8,12]=6
        t[...,0,1]=0
        land_loss(z,t).backward()
        self.assertLess(z.grad[0,6,-1,-1],0)
        self.assertLess(z.grad[0,0,0,0],0)
        self.assertFalse(z.grad[:,:,1,:].any())
        c=torch.zeros(1,1,9,13)
        c[...,0,1]=-1
        c[...,8,12]=1
        score=torch.zeros(1,1,2,2,requires_grad=True)
        support_loss(score,c).backward()
        self.assertEqual(score.grad[0,0,0,0],0)
        self.assertLess(score.grad[0,0,1,1],0)
        self.assertGreater(score.grad[0,0,1,0],0)
        self.assertEqual(support_loss(score,torch.full_like(c,-1)).item(),0.)

    def test_warm_start_exact_and_optional_heads(self):
        device=torch.device("cpu")
        tuned=Tuning(vision_layers=1,native_fusion=True,adaptive_fusion=True,multiscale=True)
        old=build("tiny-dense",tuned,device).eval()
        cfg=dict(tuning=asdict(tuned),model="tiny-dense",smoke=True)
        with tempfile.TemporaryDirectory() as tmp:
            save(old,tmp,cfg)
            old,_=open_checkpoint(tmp,device)
            tune=Tuning(**{**asdict(tuned),**dict.fromkeys(atlas.WEIGHTS,True)})
            new=build("tiny-dense",tune,device)
            warm_start(new,tmp,dict(cfg,tuning=asdict(tune)))
            for name,size in atlas.PARAMS.items():
                self.assertEqual(sum(p.numel() for p in getattr(new,name).parameters()),size)
            for task in ("segment","change","detect"):
                n=2 if task=="change" else 1
                x=torch.randn(n,3,64,64)
                native=torch.randint(0,256,(n,3,65,81),dtype=torch.uint8)
                kwargs=dict(images=x,prompt="测试",native=native,supervise=task)
                new.eval()
                with torch.no_grad():
                    a,b=old(**kwargs),new(**kwargs)
                self.assertTrue(torch.equal(a["output"],b["output"]))
                self.assertNotIn("land_logits",b)
                if n==2 or task=="segment":
                    self.assertEqual(b["output"].shape[-2:],(65,81))
                if task=="segment":
                    new.train()
                    pred=new(**kwargs,paired_prompt="另一个类别",joint_land=True)
                    self.assertEqual(pred["land_logits"].shape,(1,11,17,21))
                    self.assertEqual(pred["edge_logits"].shape,(2,1,65,81))
            with self.assertRaises(ValueError):
                new.eval()(**kwargs,joint_land=True)

    def test_factorial_and_resume(self):
        self.assertEqual(set(atlas.JOBS.values())|{(0,0,0)},set(itertools.product((0,1),repeat=3)))
        self.assertEqual(len(atlas.JOBS),8)
        for name in atlas.JOBS:
            for resume in (None,"checkpoint-250"):
                expected=zoom.args(atlas.ref(name),resume)
                expected[expected.index("--out")+1]=str(atlas.ROOT/name)
                actual=atlas.args(name,resume)
                self.assertEqual(actual[:len(expected)],expected)
                for key in atlas.WEIGHTS:
                    self.assertEqual("--"+key.replace("_","-") in actual,key in atlas.enabled(name))

    def test_queue_requires_both_lanes_and_all_validations(self):
        shell=Path("scripts/run_atlas.sh").read_text()
        jobs=[k for line in shell.splitlines() if "jobs=(" in line
              for k in line.split("jobs=(")[1].split(")")[0].split()]
        self.assertCountEqual(jobs,atlas.JOBS.keys())
        self.assertLess(shell.index("lane1.finished"),shell.index("logs/refine-"))
        self.assertLess(shell.index("scripts.atlas gate"),shell.index("for name in"))
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"
            root=Path(tmp)/"next"
            prior.mkdir()
            root.mkdir()
            with patch.object(zoom,"ROOT",prior),patch.object(atlas,"ROOT",root), \
                 patch.object(zoom,"verified",return_value={"sha256":"checked"}):
                (root/"ready.json").write_text(json.dumps(atlas.expected()))
                (prior/"lane0.finished").touch()
                with self.assertRaisesRegex(ValueError,"lane unfinished"):
                    atlas.gate()
                (prior/"lane1.finished").touch()
                for k in zoom.JOBS:
                    (prior/(k+".state")).write_text("complete")
                    for phase in zoom.PHASES:
                        if (k,phase)!=("combined77","legacy"):
                            (prior/f"{k}.{phase}.done").touch()
                with self.assertRaisesRegex(ValueError,"Incomplete previous"):
                    atlas.gate()
                (prior/"combined77.legacy.done").touch()
                for arm in ("fresh","fresh77"):
                    (prior/arm).mkdir()
                    (prior/arm/"checked.json").write_text('{"sha256":"checked"}')
                atlas.gate()
                (root/"ready.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"plan changed"):
                    atlas.gate()

    def test_swift_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root)
            def train(name,*extra):
                cmd=[sys.executable,"mapping.py","train","--smoke","dense","--native-fusion",
                     "--land-aux",".2","--edge-decoder",".1","--change-decoder",".08",
                     "--pair-queries","--land-d4","--zoom-land","--size","64","--accumulate","1",
                     "--save-steps","3","--epochs","2","--data",tmp,"--out",str(root/name),*extra]
                p=subprocess.run(cmd,env=dict(os.environ,HF_HUB_OFFLINE="1",USE_SWIFT_V5="0"),
                                 capture_output=True,timeout=240)
                self.assertEqual(p.returncode,0,(p.stdout+p.stderr)[-2000:])
                return open_checkpoint(root/name/"final",torch.device("cpu"))
            first,meta=train("first")
            self.assertEqual(meta["land_units"],1)
            self.assertEqual(meta["land_labels"],list(LABELS))
            chk=root/"first/checkpoint-3"
            mid,_=open_checkpoint(chk,torch.device("cpu"))
            second,_=train("resumed","--resume",str(chk))
            for key in atlas.WEIGHTS:
                self.assertTrue(any(not torch.equal(v,first.state_dict()[k]) for k,v in mid.state_dict().items()
                                    if k.startswith(key+".")))
            torch.testing.assert_close(first.state_dict(),second.state_dict(),rtol=1e-5,atol=1e-6)
