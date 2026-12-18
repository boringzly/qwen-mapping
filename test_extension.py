import unittest

import numpy as np

from scripts.extension_experiment import arguments, PARENT, dataset
from scripts.extension_manifest import air_pairs, replace
from scripts.extension_scores import masks, paired_masks, NAMES, changes
from scripts.extension_eval import choose_change, verify
from scripts.parcel_inventory import split


class ExtensionTests(unittest.TestCase):
    def test_parcel_holdout_has_a_buffer(self):
        self.assertEqual([split(i) for i in (0,7,8,9,42)],["val","val","buffer","train","train"])

    def test_training_arguments_only_change_input_and_destination(self):
        schedules=[]
        for arm in "ABC":
            args=arguments(arm)
            self.assertEqual(args[args.index("--init-from")+1],str(PARENT/"final"))
            self.assertEqual(args[args.index("--data")+1],str(dataset(arm)))
            self.assertNotIn("--nir-mode",args)
            for field in ("--out","--data"):
                args[args.index(field)+1]="same"
            schedules.append(args)
        self.assertEqual(schedules[0],schedules[1])
        self.assertEqual(schedules[1],schedules[2])

    def test_air_pair_slots(self):
        rows={}
        for i in range(600):
            counts=[1000 if (j+i)%7<4 else 0 for j in range(7)]
            rows[str(i)]=dict(split="train",counts=[0]+counts,sheet=str(i%20))
        pairs=air_pairs(rows,True)
        self.assertEqual(len({k for k,*_ in pairs}),420)
        self.assertEqual(sum(both for _,_,both in pairs),270)
        for k,(a,b),both in pairs:
            self.assertGreater(rows[k]["counts"][a],0)
            self.assertEqual(bool(rows[k]["counts"][b]),both)
        base=[dict(split="train",instruction="提取耕地",query="耕地",category=1,dataset="land-cover-v2",ignore_index=255)]*2
        tile=dict(requests=[7,2],image="air/train.jpg",mask="air/train.png",group="g",split="train")
        steel,road=replace(base,tile,True)
        self.assertEqual(steel["instruction"],"提取彩钢房")
        self.assertEqual(road["instruction"],"提取道路")
        self.assertEqual(road["dataset"],base[0]["dataset"])
        self.assertNotIn("ignore_index",road)
        self.assertEqual(road["size"],[1024,1024])

    def test_boundary_and_spatial_pairing(self):
        rows={f"segment/default/1@{g}":dict(n=1,routed=1,tp=4,fp=1,fn=5,empty=0) for g in range(4)}
        edges={k:dict(pred_hit=1,pred_edges=4,gold_hit=6,gold_edges=8) for k in rows}
        ref=dict(by_source=rows,spatial_diagnostics=edges,
                 metrics={"segment/default":dict(foreground_iou=.4,n=4,routed=4,empty_false_pixel_rate=0.)})
        stats,g,_=masks(ref,["class"])
        self.assertEqual(stats["macro"],.4)
        self.assertEqual(stats["edge"],.375)
        alternative={key:{"class":[6,1,3,4,4,8,8]} for key in g}
        p=paired_masks(dict(prior=g,A=g,B=g,C=alternative),["class"],50)
        self.assertAlmostEqual(p["C − B"]["macro"][0],20.)
        self.assertEqual(p["C − B"]["edge"],[62.5]*3)
        self.assertEqual(p["B − A"]["edge_omissions"],[0.]*4)
        with self.assertRaisesRegex(ValueError,"Unmatched"):
            paired_masks(dict(prior=g,A=g,B=g,C={}),["class"],50)

    def test_transition_and_stratum_boundaries(self):
        p=np.array([0]*12603+[1]*803+[10]*3161+[11]*5681)
        pixels=np.full(len(p),1000)
        x=np.zeros((len(p),len(NAMES),3),dtype=np.int64)
        x[:,:,2]=p[:,None]
        x[12603,3]=(1,0,0)
        x[14000,2]=(1,0,9)
        m,e=changes(x,p,pixels,repeats=4)
        self.assertEqual(m["C"]["tiny_miss"],802)
        self.assertEqual(m["C"]["small_precision"],1.)
        self.assertEqual(m["A"]["small_precision"],0.)
        self.assertEqual(e["C − B"]["small_found"],1)
        self.assertEqual(e["C − B"]["small_lost"],1)
        self.assertEqual(e["C − B"]["tiny_lost"],0)
        self.assertEqual(len(choose_change([dict(positive=i,pixels=1000) for i in p])),12)

    def test_protocol_guard(self):
        with self.assertRaisesRegex(ValueError,"Protocol"):
            verify(dict(variant="aerial",weight="abc"),dict(variant="aerial",weight="def"))
