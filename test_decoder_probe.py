import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import numpy as np
from PIL import Image

import mapping
from qwen_rs.decoder_probe import CD, SEG, component_counts, change_masks, error_zones, segment_masks, row_digest
from qwen_rs.runtime import evaluate
from scripts.decoder_report import segment, change, area_sweep, zone_counts
from scripts.shape_audit import geometry, compare


class Net:
    def eval(self):
        return self

    def __call__(self, images, prompt, native):
        z = images[:1,:1].contiguous()
        return {"task":prompt,"route":torch.zeros(3),"output":z}


def sample(i, task, area=9):
    n = 2 if task=="change" else 1
    t = torch.zeros(1,1,32,48)
    t[...,0,:] = -1
    t[...,7,10:10+area] = 1
    x = torch.full((n,3,32,48),-1.)
    x[...,7,9:14] = .9
    x[...,7,14:17] = .05
    x[...,7,18:21] = -.02
    x[...,0,0:2] = 1
    return dict(id=str(i),task=task,prompt=task,variant="default",source=f"{i}@0" if n==1 else "cd",
                images=x,native=((x+1)*127.5).byte(),target=t,size=(48,32))


class ProbeTest(unittest.TestCase):
    def test_edge_strip_and_absent_class_errors_do_not_overlap(self):
        valid = torch.ones(13,23,dtype=torch.bool)
        valid[:,0] = False
        gold = torch.zeros_like(valid)
        gold[:,1:11] = True
        mask = gold.clone()
        mask[0,0] = mask[0,13] = mask[0,14] = True
        mask[0,1] = mask[0,8] = False
        # Transition columns 10 and 11, so the inclusive strip spans 8 through 13.
        v = error_zones(mask,gold,valid)
        self.assertEqual(v,dict(near_fp=1,near_fn=1,interior=91))
        src = {"segment/default/1@0":dict(tp=128,fp=9,fn=2,empty_fp=7)}
        groups = zone_counts(src,{"1@0":v},["耕地"])
        self.assertEqual(groups["耕地"],dict(near=2,extra=1,miss=1,absent=7,interior=91,errors=11,tp=128))
        src["segment/default/1@0"]["empty_fp"] = 9
        with self.assertRaises(ValueError):
            zone_counts(src,{"1@0":v},["耕地"])

    def test_predict_writes_extra_masks_only_when_requested(self):
        meta = dict(tuning=dict(native_fusion=True), model="test", size=32, smoke=True)
        for task, names in (("segment", SEG), ("change", CD)):
            s = sample(0, task)
            with self.subTest(task=task), TemporaryDirectory() as tmp, \
                 patch("mapping.open_checkpoint", return_value=(Net(), meta)), \
                 patch("mapping.read_inputs", return_value=(s, s["size"])), patch("builtins.print"):
                for compare in (False, True):
                    out = Path(tmp)/str(compare)
                    mapping.inference(SimpleNamespace(action="predict", checkpoint=None, model=None,
                        prompt=task, images=[], threshold=.3, out=out, compare_masks=compare))
                    r = json.loads((out/"result.json").read_text(encoding="utf8"))
                    with Image.open(out/r["mask"]) as im:
                        base = np.asarray(im).copy()
                    if not compare:
                        self.assertNotIn("decoders", r)
                        self.assertEqual(len(list(out.glob("*.png"))), 1)
                        original = base
                        continue
                    np.testing.assert_array_equal(base, original)
                    self.assertEqual(tuple(r["decoders"]), names)
                    for row in r["decoders"].values():
                        with Image.open(out/row["file"]) as im:
                            m = np.asarray(im)
                            self.assertTrue(np.isin(m, [0,255]).all())
                            self.assertEqual(row["foreground"], np.count_nonzero(m))
                            self.assertEqual(row["changed"], np.count_nonzero(m!=base))

    def test_guidance_and_no_frame_padding(self):
        raw=torch.ones(32,40)
        native=torch.zeros(1,3,32,40,dtype=torch.uint8)
        self.assertTrue(all(m.all() for m in segment_masks(raw,native)))
        raw[:,:19]=-2
        base,box,guided=segment_masks(raw,native)
        self.assertTrue(torch.equal(box,guided))
        native[:,:,:,19:]=255
        base,box,guided=segment_masks(raw,native)
        self.assertTrue(torch.equal(base,guided))
        self.assertFalse(torch.equal(base,box))
        with self.assertRaises(ValueError):
            segment_masks(raw,native[:,:,:,:30])

    def test_dual_thresholds_and_support_radius(self):
        z=torch.full((7,11),-2.)
        z[3,4]=1
        z[3,6]=-.1
        z[3,7]=-.1
        z[3,8]=.2
        base,low,high,trim,grow=change_masks(z)
        self.assertEqual([m.sum().item() for m in (base,low,high,trim,grow)],[2,4,1,1,3])
        self.assertTrue(grow[3,6] and not grow[3,7])
        self.assertTrue(base[3,8] and not trim[3,8])
        self.assertTrue(all((x<=y).all() for x,y in zip((high,trim,base,grow),(trim,base,grow,low))))

    def test_full_evaluation_matches_original_and_detects_drift(self):
        samples = [sample(i,"segment") for i in range(1,11)]+[sample(i+11,"change",n) for i,n in enumerate((0,1,9))]
        args = (Net(),samples,torch.device("cpu"),.3)
        old = evaluate(*args,review=True,diagnostics=True)
        r = evaluate(*args,review=True,diagnostics=True,probe_masks=True)
        check = copy.deepcopy(r)
        check.pop("decoder_probe")
        for item in check["review"]:
            item.pop("decoders")
        self.assertEqual(old,check)
        self.assertEqual(segment(r,formal=False)["rows"]["base"]["classes"]["耕地"]["iou"],.7)
        changes = change(r,r["review"],formal=False)["rows"]
        self.assertEqual(changes["base"]["empty"],1)
        self.assertEqual(row_digest(r["review"]),row_digest(r["review"][::-1]))
        with self.assertRaises(ValueError):
            change(r,r["review"])
        r["review"][0]["decoders"][1][1]+=1
        with self.assertRaisesRegex(ValueError,"digest"):
            change(r,r["review"],formal=False)
        r["decoder_probe"]["segments"]["base"]["1@0"]["tp"]+=1
        with self.assertRaisesRegex(ValueError,"Primary"):
            segment(r,formal=False)

    def test_probe_failure_keeps_primary_metrics(self):
        x=sample(1,"segment")
        x["native"]=x["native"][...,:12,:12]
        with patch("traceback.print_exc"):
            p=evaluate(Net(),[x],torch.device("cpu"),.3,probe_masks=True)
        self.assertEqual(p.pop("decoder_probe")["error"],"ValueError")
        self.assertEqual(p,evaluate(Net(),[x],torch.device("cpu"),.3))

    def test_wrong_auto_route_stays_empty(self):
        x=sample(1,"change")
        x["prompt"]="segment"
        result=evaluate(Net(),[x],torch.device("cpu"),.3,review=True,probe_masks=True)
        self.assertFalse(result["review"][0]["routed"])
        self.assertEqual(result["review"][0]["decoders"],[[0,0]]*5)

    def test_component_connectivity_and_exact_coverage_threshold(self):
        label=torch.zeros(50,50,dtype=torch.bool)
        label[0,0]=label[1,1]=True
        label[5:9,5:9]=True
        label[12:17,12:17]=True
        label[22:32,22:32]=True
        self.assertEqual(geometry(label.numpy()),(4,100,37,1,2,1,1,0))
        masks=torch.zeros(len(CD),50,50,dtype=torch.bool)
        masks[:,1,1]=True
        masks[:,5,5:9]=True
        masks[:,22:27,22:32]=True
        groups=component_counts(label,masks,[[55,0,88]]*len(CD))
        self.assertEqual(groups["base"]["1-16"],dict(n=2,hit=2,half=1,tp=5,pixels=18))
        self.assertEqual(groups["trim"]["17-64"]["hit"],0)
        self.assertEqual(groups["high"]["65-256"]["half"],1)
        with self.assertRaisesRegex(ValueError,"intersection"):
            component_counts(label,masks,[[54,0,89]]*len(CD))

    def test_equal_width_area_strata(self):
        flags=np.arange(10)<5
        pos=np.array([10]*3+[20]*2+[10]*5)
        area=np.full(10,512**2)
        r=compare(flags,~flags,pos,area,flags,flags,~flags)
        self.assertEqual(r["adjusted"],dict(groups=1,weight=3,left=1.,right=0.))
        with self.assertRaises(ValueError):
            compare(flags,flags,pos,area,flags,flags,~flags)

    def test_area_filter_uses_predicted_pixels_and_includes_cutoff(self):
        rows=area_sweep(np.array([1,0,0]),np.array([0,1,0]),np.array([4,0,0]),np.full(3,10000))
        self.assertEqual(rows[3]["ppm"],100)
        self.assertEqual(rows[3]["hit"],1)
        self.assertEqual(rows[3]["empty"],1)
        self.assertEqual(rows[4]["alerts"],0)
