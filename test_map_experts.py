import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch
from qwen_rs.experts import consensus, land_query
from qwen_rs.map_supervision import teacher_loss
from qwen_rs.mask_training import augment
from qwen_rs.specialist import Specialist, objective
from scripts.map_data import PALETTE, paint, key
from scripts.map_flux import colors
from scripts.map_sam import agreement, candidates
from scripts import map_joint


class ExpertTests(unittest.TestCase):
    def test_single_and_paired_teachers_attached_only_on_train(self):
        from test_atlas import fixture
        from qwen_rs.data import Instructions, model_inputs
        from qwen_rs.map_supervision import MapSupervision, digest, tile
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root)
            ds=Instructions(root,"train",64,True)
            ds.pair_queries(42)
            ds.enable_land()
            r=[ds.items[j][0] for j in ds.units[-1]]
            k=tile(r[0])
            teacher=MapSupervision.__new__(MapSupervision)
            teacher.root=root
            (root/"land"/"soft").mkdir(parents=True)
            (root/"teacher").mkdir()
            mask=root/"teacher"/(k+".png")
            Image.fromarray(np.ones((64,64),np.uint8)).save(mask)
            soft=root/"land"/"soft"/(k+".npy")
            np.save(soft,np.broadcast_to(np.arange(11,dtype=np.uint8)[:,None,None],(11,64,64)))
            teacher.index=dict(land={k:digest(soft)},teacher={k:dict(sha=digest(mask))})
            ds.map_teacher=teacher
            s=ds[-1]
            self.assertEqual(s["expert_prob"][:,0,0,0].tolist(),[x["foreground"] for x in r])
            self.assertEqual(int(s["sam_agree"].sum()),4096)
            self.assertEqual(set(model_inputs(s,"cpu")),{"images","native"})
            self.assertNotIn("sam_agree",ds[0])
            with self.assertRaises(ValueError):
                teacher.attach({},[dict(r[0],split="val")])
            np.save(soft,np.zeros((11,64,64),np.uint8))
            with self.assertRaises(ValueError):
                ds[-1]

    def test_expert_routes(self):
        from scripts.expert_predict import route
        self.assertEqual(route("detect","框出大棚",(512,512),"joint"),("boxes",None))
        self.assertEqual(route("change","找出变化",(512,512),"joint"),("change_review",None))
        self.assertEqual(route("segment","提取水体",(512,512),"joint"),("joint",3))
        self.assertEqual(route("segment","提取水体",(1024,512),"joint"),("border_review",3))
        self.assertEqual(route("segment","大棚和林地",(512,512),"joint"),("unsupported",None))

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_legend_and_unknown(self):
        y=np.arange(11,dtype=np.uint8)[None]
        raw=paint(y)
        self.assertEqual(raw.shape,(1,11,3))
        result,accept=colors(raw)
        np.testing.assert_array_equal(result,y)
        self.assertTrue(accept.all())
        self.assertFalse(colors(np.array([[[60,150,240]]],np.uint8))[1].any())
        self.assertEqual(land_query("提取水域"),3)
        with self.assertRaises(ValueError):
            land_query("耕地和林地")

    def test_consensus_cannot_veto_confidence(self):
        z=np.full((32,32),-2.)
        z[10:20,10:20]=2.
        z[10,10:20]=.3
        sam=z>=1
        valid=np.ones_like(sam)
        mask,meta=consensus(z,sam,sam.astype(int),valid,1)
        self.assertEqual(meta["flips"],10)
        np.testing.assert_array_equal(mask,sam)
        for code,ok in ((np.zeros_like(sam),valid),(sam,~valid)):
            np.testing.assert_array_equal(consensus(z,sam,code,ok,1)[0],z>=0)

    def test_missing_and_agreeing_edges(self):
        y=np.zeros((64,64),np.uint8)
        y[4:22,15:42]=1
        [(region,box)]=list(candidates(y))
        self.assertTrue(all(0<=x<=1 for x in box))
        self.assertTrue(agreement(y,region,region).any())
        self.assertFalse(agreement(y,region,np.zeros_like(region)).any())
        self.assertFalse(agreement(np.full_like(y,255),region,region).any())

    def test_reference_copy_veto_and_target_refinement(self):
        from scripts.expert_predict import check_reference
        from scripts.map_guided import edits, decode_binary
        z=np.full((32,32),-2.)
        z[10:20,10:20]=2.
        z[10,10:20]=.3
        sam=z>=1
        code=sam.astype(np.uint8)
        ok=np.ones_like(sam)
        result,stats=check_reference(z,sam,code,ok,1,code)
        np.testing.assert_array_equal(result,z>=0)
        self.assertTrue(stats["copy_veto"])
        self.assertFalse(stats["accepted"])
        self.assertEqual(stats["flips"],0)
        result,stats=check_reference(z,sam,code,ok,1,1-code)
        self.assertEqual(stats["flips"],10)
        np.testing.assert_array_equal(result,sam)
        raw=np.repeat((code*255)[:,:,None],3,axis=2)
        pred,conf=decode_binary(raw)
        np.testing.assert_array_equal(pred,sam)
        self.assertTrue(conf.all())
        gold=code.astype(float)
        gold[10,10:12]=-1
        gold[10,12:15]=1
        self.assertEqual(edits(z>=0,pred,gold),dict(corrected=5,damaged=3,valid=1022))
        self.assertFalse(decode_binary(np.full_like(raw,128))[1].any())

    def test_expert_exchange_and_loss(self):
        x=torch.randint(0,256,(1,2,3,64,96),dtype=torch.uint8)
        change=Specialist("change").eval()
        with torch.no_grad():
            z=change(x)
            torch.testing.assert_close(z,change(x.flip(1)))
            self.assertTrue(torch.isfinite(objective(z,torch.zeros(1,64,96))))
            out=Specialist("land").eval()(x[:,:1])
            self.assertEqual(out.shape,(1,11,64,96))
            self.assertTrue(torch.isfinite(objective(out,torch.full((1,64,96),255))))

    def test_paired_teachers_and_invalid_pixels(self):
        y=torch.zeros((1,1,6,10))
        y[:,:,2:4]=1
        y[:,:,:,0]=-1
        q=torch.zeros_like(y,requires_grad=True)
        other=torch.zeros_like(y,requires_grad=True)
        s=dict(target=y,paired_target=y,expert_prob=torch.cat((y,y),0).clamp_min(0).byte()*255,
               sam_agree=(y>0).byte(),source="land-cover-v2",task="segment",id="a",size=(10,6))
        a=augment(s,dict(land_d4=True,seed=42))
        torch.testing.assert_close((a["target"]>0).byte(),a["sam_agree"])
        torch.testing.assert_close(a["expert_prob"][:1],a["sam_agree"]*255)
        loss=teacher_loss(dict(output=q,paired=dict(output=other)),s)
        loss.backward()
        for p in (q,other):
            self.assertFalse(p.grad[:,:,:,0].any())
            self.assertTrue((p.grad[y>0]<0).all())
            self.assertTrue((p.grad[y==0]>0).all())

    def test_matched_plans(self):
        from qwen_rs.map_supervision import tile
        from scripts.scale import args
        self.assertEqual(tile(dict(images=["水域"])),key(dict(images=["水域"])))
        self.assertEqual(len(map_joint.JOBS),22)
        for name,(base,mode,weight,vision) in map_joint.JOBS.items():
            cmd=map_joint.args(name)
            expected=args(base)
            expected[expected.index("--out")+1]=str(map_joint.ROOT/name)
            expected[expected.index("--vision-lr")+1]=vision
            self.assertEqual(cmd[:len(expected)],expected)
            if mode:
                self.assertEqual(cmd[cmd.index("--map-teacher")+1],mode)
                self.assertEqual(float(cmd[cmd.index("--map-weight")+1]),weight)
