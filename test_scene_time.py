from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from qwen_rs.backbone import Tuning
from qwen_rs.runtime import build, save, warm_start, open_checkpoint
from qwen_rs.map_refiner import refine_loss
from qwen_rs.scene_time import ChangeVideo,consistency,FrequencyAlign
from qwen_rs.paraphrase import supervision_digest
from test_atlas import fixture


class SceneTimeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(2)

    def test_frequency(self):
        m=FrequencyAlign()
        x=torch.randn(2,64,17,19)
        y=m(x)
        torch.testing.assert_close(y,m(x.flip(0)).flip(0))
        same=x[:1].repeat(2,1,1,1)
        torch.testing.assert_close(m(same),same,atol=2e-6,rtol=1e-5)
        y.square().sum().backward()
        for p in m.parameters():
            self.assertGreater(p.grad.abs().sum().item(),0)

    def test_video(self):
        m=ChangeVideo()
        f=torch.randn(2,64,17,20)
        args=(torch.zeros(1,1,67,79),torch.randn(1,32,34,40),torch.randn(1,107,17,20))
        a=m(f,*args)[1]["video"]
        b=m(f.flip(0),*args)[1]["video"]
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-4)
        self.assertGreater((a-m(f*0,*args)[1]["video"]).abs().sum().item(),0)
        a.sum().backward()
        self.assertGreater(m.middle.grad.abs().sum().item(),0)
        with self.assertRaises(ValueError):
            m(f[:1],*args)

    def test_teacher_prefix(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"train"
            q=Path(folder)/"other"/"train"
            q.parent.mkdir()
            p.write_text("{}\n")
            for key in ("val","train"):
                q.write_text("{}\n"+json.dumps(dict(split=key,task="change",dataset="cd-extension")))
                if key=="val":
                    with self.assertRaises(ValueError):
                        supervision_digest(p,q)
                else:
                    self.assertEqual(supervision_digest(p,q),supervision_digest(None,p))
            p.write_text("changed")
            with self.assertRaises(ValueError):
                supervision_digest(p,q)

    def test_consistency(self):
        p=torch.randn(1,1,5,6,requires_grad=True)
        q=-p.detach().clone().requires_grad_(True)
        x=dict(output=p)
        self.assertEqual(float(consistency(x,x,dict(target=p*0)).detach()),0)
        t=torch.ones_like(p)
        t[...,0]=-1
        loss=consistency(x,dict(output=q),dict(target=t))
        loss.backward()
        self.assertEqual(p.grad[...,0].abs().sum(),0)
        self.assertGreater(p.grad.abs().sum(),0)

    def test_compatibility(self):
        d=torch.device("cpu")
        tune=Tuning(native_fusion=True,query_decoder=True,semantic_bridge=True,change_decoder=True,evidence_decoder=4)
        settings=dict(tuning=asdict(tune),model="tiny-dense",smoke=True)
        old=build("tiny-dense",tune,d).eval()
        with tempfile.TemporaryDirectory() as folder:
            save(old,folder,settings)
            for mode in (7,8,9,12):
                settings["tuning"]["evidence_decoder"]=mode
                net=build("tiny-dense",Tuning(**settings["tuning"]),d)
                warm_start(net,folder,settings)
                for task in ("segment","change","detect"):
                    n=2 if task=="change" else 1
                    args=dict(images=torch.randn(n,3,64,64),prompt="提取水域",supervise=task,
                              paired_prompt="分割居民地" if task=="segment" else None,
                              native=torch.randint(256,(n,3,67,79),dtype=torch.uint8))
                    net.eval()
                    with torch.no_grad():
                        torch.testing.assert_close(net(**args)["output"],old(**args)["output"],rtol=0,atol=0)
                    net.train()
                    if task=="detect":
                        continue
                    s=net(**args)
                    t=torch.zeros_like(s["output"])
                    t[...,4:8,4:7]=1
                    inputs=dict(target=t)
                    if task=="segment":
                        inputs.update(land_target=t.long(),class_targets=torch.tensor([3,5]),paired_target=1-t)
                    loss=s["output"].mean()
                    if "refinement" in s:
                        loss=loss+refine_loss(s,inputs)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    branch=net.evidence_decoder.scene_time
                    if task=="segment" and mode not in (8,12):
                        self.assertGreater(branch.land.select[-1].weight.grad.abs().sum().item(),0)
                    if task=="change" and mode!=7:
                        self.assertGreater(branch.time.middle.grad.abs().sum().item(),0)
                del s,net,loss

    def test_swift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root)
            d=torch.device("cpu")
            tune=Tuning(native_fusion=True,query_decoder=True,semantic_bridge=True,change_decoder=True,evidence_decoder=4)
            net=build("tiny-dense",tune,d)
            save(net,root/"old",dict(tuning=asdict(tune),model="tiny-dense",smoke=True))
            del net
            def train(name,*extra):
                cmd=[sys.executable,"mapping.py","train","--smoke","dense","--native-fusion","--pair-queries",
                     "--size","64","--accumulate","1","--save-steps","3","--epochs","2","--data",tmp,
                     "--query-decoder",".25","--semantic-bridge",".2","--change-decoder",".08",
                     "--evidence-decoder","9","--synonyms","--out",str(root/name),*extra]
                p=subprocess.run(cmd,env=dict(os.environ,HF_HUB_OFFLINE="1",USE_SWIFT_V5="0"),capture_output=True,timeout=300)
                self.assertEqual(p.returncode,0,(p.stdout+p.stderr)[-1800:])
                self.assertIn(b"synonym",p.stdout+p.stderr)
                return open_checkpoint(root/name/"final",d)
            first,meta=train("trial","--init-from",str(root/"old"))
            final,meta2=train("resumed","--resume",str(root/"trial/checkpoint-3"))
            self.assertEqual(meta,meta2)
            for k,v in first.state_dict().items():
                torch.testing.assert_close(v,final.state_dict()[k])
