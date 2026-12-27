from unittest import TestCase
import numpy as np

from qwen_rs.change_components import gate, proposals, VARIANTS


class ChangeComponents(TestCase):
    def test_threshold_and_holes(self):
        a = np.zeros((100,100),bool)
        a[:10,:10] = True
        a[20:30,20:30] = True
        a[30,30] = True
        a[70,88] = True
        b = np.zeros_like(a)
        b[0,0] = b[20,20] = b[40,40] = True
        v = proposals(a,b)
        self.assertEqual(tuple(v),VARIANTS)
        self.assertEqual([m.sum() for m in v.values()],[2,201,101,102])
        self.assertTrue(v["linked"][30,30])
        self.assertFalse(v["regional"][30,30])
        self.assertTrue(v["regional"][9,9] and v["keep_small"][70,88])
        self.assertFalse(v["regional"][70,88] or v["linked"][40,40])
        self.assertEqual(a.sum(),202)
        self.assertEqual(b.sum(),3)

    def test_large_unsupported_components_and_background(self):
        z = np.zeros((32,24),bool)
        full = ~z
        for a,b in ((z,z),(z,full),(full,z)):
            self.assertFalse(any(x.any() for x in proposals(a,b).values()))
        self.assertTrue(all(v.all() for v in proposals(full,full).values()))

    def test_geometry_and_subset(self):
        rng = np.random.default_rng(11)
        for h,w in ((512,512),(1024,1024),(301,509)):
            a,b = rng.random((2,h,w))<.31
            v = proposals(a,b)
            for k,x in proposals(np.rot90(a),np.rot90(b)).items():
                self.assertTrue(np.array_equal(np.rot90(v[k]),x))
            for k,x in v.items():
                self.assertFalse((~a & x).any() or (v["intersection"] & ~x).any(),k)
            self.assertFalse((v["regional"] & ~v["linked"]).any())
            self.assertFalse((v["regional"] & ~v["keep_small"]).any())

    def test_whole_mask_gate(self):
        self.assertEqual(gate([0,100,101,111],[10000,10001,10001,111]).tolist(),[False,False,True,True])
        with self.assertRaises(ValueError):
            gate([-1], [100])
        with self.assertRaises(ValueError):
            gate([0,1], [100])
        with self.assertRaises(ValueError):
            gate([1.5], [100])

    def test_replay_without_replacing_small_masks(self):
        from unittest.mock import patch
        from scripts import change_components as study
        def counts(x):
            return np.array([[0,i,10,10,10000] for i in x],np.int64)
        q = counts([0,100,101,300])
        candidates = {k:counts([3,8,4,5]) for k in study.CHALLENGERS}
        candidates["joint"] = counts([7,20,201,100])
        match = counts([3,4,110,123])
        ref = dict(det=.5,weights="frozen",routes=[1,2,1],change=[0,20,110,100])
        with patch.object(study.trial,"change",side_effect=lambda a:a[:,1].tolist()), \
             patch.object(study.trial,"paired_change",return_value={}):
            result = study.route(candidates,q,match,ref)
            for row in result["modes"].values():
                self.assertEqual(row["change"],[0,20,4,5])
                self.assertEqual(sum(map(sum,row["localization"]["matrix"])),4)
            self.assertEqual(result["large"],2)

    def test_packed_replay_failure_and_recount(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts import change_components as s
        with TemporaryDirectory() as path, patch.object(s,"N",8), patch.object(s,"guard"), \
             patch.object(s,"OUT",Path(path)), patch.object(s.ev,"OUT",Path(path)):
            p = Path(path)
            s.write(p/"plan.json",{})
            rows = [dict(images=[str(i)],size=(32,32)) for i in range(8)]
            masks = {k:np.zeros((32,32),bool) for k in s.ev.MODELS}
            masks["control"][2:8,2:8] = True
            masks["equal"][4:6,4:6] = True
            truth = masks["equal"].astype(np.uint8)
            for i,row in enumerate(rows):
                mp,log = p/f"pair-{i:05}.npy",p/f"pair-{i:05}.json"
                np.save(mp,s.ev.packed(masks),allow_pickle=False)
                s.write(log,dict(config=s.FROZEN,i=i,key=s.key(row),sha=s.checksum(mp)))
                s.write(p/f"progress{i}.json",dict(n=1,total=1,config=s.FROZEN))
                s.write(p/f"worker{i}.json",{log.name:s.checksum(log)})
            with patch.object(s,"target",return_value=truth):
                a,h = s.tally(p,rows,"score")
                b,h2 = s.tally(p,rows,"check")
                self.assertEqual(h,h2)
                self.assertEqual(a["regional"][0].tolist(),[4,0,0,4,1024])
                self.assertEqual(a["linked"][0].tolist(),[4,32,0,4,1024])
                self.assertTrue(all(np.array_equal(a[k],b[k]) for k in s.ARMS))
                np.save(mp,np.zeros(3))
                with self.assertRaises(ValueError):
                    s.tally(p,rows,"check")

    def test_input_validation(self):
        a = np.ones((5,9),bool)
        for x in (a.astype(np.uint8), a.T, a[0], a[None], a[:0], None):
            with self.assertRaises(ValueError):
                proposals(a,x)
