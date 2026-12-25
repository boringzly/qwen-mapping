import unittest
from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np

from scripts.registered_panel import indices
from scripts.registered_score import MODES, variants


class RegisteredTest(unittest.TestCase):
    def setUp(self):
        self.z = np.full((10,10),-.3,np.float32)
        self.z[:,:6] = .3
        self.z[0,5] = .75
        self.sam = self.z>=0
        self.sam[:,5] = False
        code = np.zeros((10,10),np.uint8)
        code[:,:5] = 6
        self.maps = dict(rgb=code,rgb_vae=code.copy())

    def predict(self,route="segment"):
        return variants(self.z,self.sam,route,"提取道路",self.maps)

    def test_same_resolution_and_confidence(self):
        self.z[2,1] = -.1
        self.sam[2,1] = False
        result = self.predict()
        self.assertEqual(set(result),set(MODES))
        self.assertTrue(result["weak_rgb"][0,5])
        self.assertFalse(result["weak_rgb"][1,5])
        self.assertFalse(result["joint_rgb"][1,5])
        self.assertTrue(result["joint_rgb"][0,5])
        self.assertTrue(result["weak_rgb_vae"][2,1])
        self.assertFalse(result["joint_rgb_vae"][2,1])
        self.maps["rgb_vae"][0,1] = 255
        with self.assertRaises((ValueError,RuntimeError)):
            self.predict()

    def test_route_and_map_rejection(self):
        out = self.predict("change")
        self.assertTrue(all(not v.any() for k,v in out.items() if k not in self.maps))
        self.assertEqual(out["rgb"].sum(),50)
        self.maps["rgb"].fill(0)
        out = self.predict()
        np.testing.assert_array_equal(out["joint_rgb"],self.z>=0)
        self.assertFalse(out["joint_rgb_vae"][1,5])

    def test_prior_reuse_without_duplicates(self):
        cached = {str(i) for i in range(0,1000,5)}
        parts = [indices(k,cached) for k in range(4)]
        self.assertEqual(sorted(i for part in parts for i in part),list(range(1000)))
        self.assertEqual([sum(str(i) in cached for i in part) for part in parts],[50]*4)

    def test_full_score_plumbing_on_tiny_grids(self):
        from scripts import registered_score as rs
        from qwen_rs.landcover import LABELS
        rows,targets = [],{}
        ref = defaultdict(Counter)
        # Two mutually exclusive labels per scene, 80 positive and 20 absent per label.
        for i in range(500):
            labels = [2*(i%5)+1,2*(i%5)+2]
            y = np.zeros((8,8),dtype=np.uint8)
            if i<400:
                y[:,:4],y[:,4:] = labels
            group = f"g{i%79:02}"
            for label in labels:
                r = dict(images=[str(i)],mask=i,group=group,foreground=label,
                         instruction=LABELS[label],size=[8,8],id=len(rows))
                rows.append(r)
                targets[rs.key(r)] = y
                ref[f"segment/default/{label}@{i%79}"].update(n=1,empty=int(i>=400),
                       empty_pixels=64 if i>=400 else 0,truth=32 if i<400 else 0,edges=16 if i<400 else 0)
        truth = {k:tuple(c[x] for x in ("n","empty","empty_pixels","truth","edges")) for k,c in ref.items()}
        def control():
            return dict(seven=[1.,1.],ten=[1.,1.],classes={k:[1.,1.] for k in LABELS[1:]})
        def prior(*_):
            return np.full((8,8),-.1,np.float32),np.zeros((8,8),bool),"segment"
        def maps(tile,_):
            return {k:targets[tile] for k in ("rgb","rgb_vae")}
        gpu = dict(classes={k:dict(iou=0.,edge=0.) for k in LABELS[1:]})
        result = {}
        with patch.multiple(rs,reference=lambda:(gpu,{},truth),guard=lambda:None,checksum=lambda p:"test",
                map_index=lambda:({},dict(rgb=control(),rgb_vae=control())),maps_for=maps,
                read_prediction=prior,write=lambda _,data:result.update(data)), \
                patch.object(rs,"target",lambda _,r:targets[rs.key(r)]),patch("builtins.print"):
            rs.score(rows,{},"test")
        self.assertEqual(len(result["effects"]),12)
        self.assertEqual(result["edits"]["weak_rgb_vae"]["corrected"],800*32)
        self.assertEqual(result["edits"]["joint_rgb_vae"]["corrected"],0)
        self.assertEqual(result["rows"]["weak_rgb_vae"]["seven"],[1.,1.])


if __name__=="__main__":
    unittest.main()
