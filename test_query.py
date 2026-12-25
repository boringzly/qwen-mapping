from dataclasses import asdict
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from qwen_rs.backbone import Tuning
from qwen_rs.query import MaskFlow, QueryDecoder, SemanticBridge, direct_loss
from qwen_rs.runtime import build, open_checkpoint, save, warm_start
from scripts import query, zoom
from test_atlas import fixture


class QueryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_plan(self):
        self.assertCountEqual([k for a in query.LANES for k in a],query.JOBS)
        self.assertEqual(set(query.JOBS.values()),set(itertools.product((0,1),repeat=2)))
        for a,b in query.PAIRS:
            self.assertEqual(query.ref(a),query.ref(b))
        for name in query.JOBS:
            for resume in (None,"checkpoint-250"):
                ctrl = zoom.args(query.ref(name),resume)
                ctrl[ctrl.index("--out")+1] = str(query.ROOT/name)
                self.assertEqual(query.args(name,resume)[:len(ctrl)], ctrl)
        for opts in (dict(semantic_bridge=True),dict(mask_flow=True),dict(query_decoder=True),
                     dict(query_decoder=True,native_fusion=True,semantic_bridge=True,land_aux=True)):
            with self.assertRaises(ValueError):
                Tuning(**opts)

    def test_temporal_exchange_and_odd_grids(self):
        net = QueryDecoder(16,32)
        x = torch.randn(2,128,4,6)
        torch.testing.assert_close(net.interact(x),net.interact(x.flip(0)),rtol=1e-4,atol=1e-5)
        maps = tuple(torch.randn(2,16,4,6,requires_grad=True) for _ in range(4))
        raw = torch.randn(2,24,33,38)
        bridge = SemanticBridge(32)
        semantic, logits = bridge(torch.cat(maps[1::2],1),raw)
        self.assertEqual(logits.shape,(2,11,17,19))
        mask = torch.randn(1,1,65,75)
        out, direct, condition = net(maps,raw[:1],torch.randn(1,64,4,6),
                                    torch.randn(1,32),mask,semantic,"change")
        self.assertEqual(out.shape,mask.shape)
        self.assertEqual(condition.shape,(1,48,17,19))
        self.assertTrue(torch.isfinite(out).all())
        direct_loss(direct,torch.zeros_like(mask),8).backward()
        for f in maps:
            self.assertGreater(f.grad.abs().sum(),0)
        self.assertGreater(bridge.label[-1].weight.grad.abs().sum(),0)
        self.assertGreater(net.exchange.linear1.weight.grad.abs().sum(),0)

    def test_flow_boundary_nodata_and_determinism(self):
        z = torch.randn(2,1,63,67)
        condition = torch.randn(2,48,16,17)
        net = MaskFlow()
        self.assertTrue(torch.equal(net(condition,z),z))
        unknown = torch.full_like(z,-1)
        self.assertEqual(direct_loss(z,unknown,2).item(),0)
        self.assertEqual(net.loss(condition,z,unknown).item(),0)
        unknown[:,:,-1,-1]=1
        net.loss(condition,z,unknown).backward()
        self.assertGreater(net.field[-1].weight.grad.abs().sum(),0)
        with torch.no_grad():
            net.field[-1].bias.fill_(.25)
            one = net(condition,z)
            torch.testing.assert_close(one,z+1)
            self.assertTrue(torch.equal(one,net(condition,z)))

    def test_tiny_dense_moe_and_old_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("tiny-dense","tiny-moe"):
                base = Tuning(native_fusion=True,change_decoder=True)
                tune = Tuning(**dict(asdict(base),query_decoder=True,semantic_bridge=True,mask_flow=True))
                device = torch.device("cpu")
                old = build(kind,base,device).eval()
                save(old,tmp,dict(tuning=asdict(base),model=kind,smoke=True))
                new = build(kind,tune,device).eval()
                warm_start(new,tmp,dict(tuning=asdict(tune),model=kind,smoke=True))
                x = torch.randn(1,3,64,64)
                rgb = torch.randint(256,(1,3,63,67),dtype=torch.uint8)
                with torch.no_grad():
                    a = old(x,"检测风机",supervise="detect",native=rgb)
                    b = new(x,"检测风机",supervise="detect",native=rgb)
                    torch.testing.assert_close(a["output"],b["output"])
                    kw = dict(native=rgb,supervise="segment")
                    two = new(x,"水域",paired_prompt="林地",**kw)
                    self.assertNotIn("land_logits",two)
                    single = new(x,"林地",**kw)
                    torch.testing.assert_close(two["paired"]["output"],single["output"],rtol=1e-3,atol=2e-5)
                    self.assertFalse({"direct","flow_input","flow_condition"} & two.keys())

    def test_swift_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            def train(name,*extra):
                cmd = [sys.executable,"mapping.py","train","--smoke","dense","--native-fusion",
                       "--pair-queries","--size","64","--accumulate","1","--save-steps","3",
                       "--epochs","2","--data",tmp,"--out",str(root/name),*extra]
                for k,v in query.WEIGHTS.items():
                    cmd.extend(["--"+k.replace("_","-"),str(v)])
                p = subprocess.run(cmd,env=dict(os.environ,HF_HUB_OFFLINE="1",USE_SWIFT_V5="0"),
                                   capture_output=True,timeout=240)
                self.assertEqual(p.returncode,0,(p.stdout+p.stderr)[-1600:])
                return open_checkpoint(root/name/"final",torch.device("cpu"))
            first,meta = train("first")
            self.assertEqual(meta["land_units"],1)
            self.assertGreater(first.mask_flow.field[-1].weight.abs().sum(),0)
            self.assertGreater(first.query_decoder.gate.weight.abs().sum(),0)
            resumed,_ = train("resumed","--resume",str(root/"first/checkpoint-3"))
            for k,v in first.state_dict().items():
                torch.testing.assert_close(v,resumed.state_dict()[k])
