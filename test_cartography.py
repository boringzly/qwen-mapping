import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from qwen_rs.cartography import KINDS,line_segments,make_head,margin
from qwen_rs.carto_loss import objective,vector_targets
from qwen_rs.vector_export import choose,export
from scripts.carto_metrics import measure,score,target_info,gap_count


class GeometryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_loss(self):
        z=torch.randn(1,1,35,39)
        rgb=torch.rand(1,3,35,39)
        for version in (1,2):
            net=make_head(version)
            y=torch.zeros(35,39,dtype=torch.uint8)
            y[11:26,4:17]=1
            y[4]=255
            for k in KINDS:
                net.zero_grad(set_to_none=True)
                out=net(z,rgb,rgb,k)
                loss=objective(out,y,k,True,version==2)
                loss.backward()
                self.assertEqual(out[1].shape,(1,5,5,5))
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in net.parameters()))
                self.assertEqual(objective(out,torch.full_like(y,255),k,True,version==2).item(),0)
            with self.assertRaises(ValueError):
                make_head(4)

    def test_roofs(self):
        z=torch.randn(1,1,129,83)
        rgb=torch.rand(1,3,129,83)
        tokens=torch.randn(1,1024,32,32)
        net=make_head(3)
        y=net(z,rgb,tokens,"building")
        self.assertEqual(y[0].shape,z.shape)
        self.assertEqual(y[1].shape,(1,5,17,11))
        truth=torch.zeros(129,83,dtype=torch.uint8)
        truth[20:77,17:50]=1
        objective(y,truth,"building",True,True,True).backward()
        self.assertTrue(net.layers["building"].project[0].weight.grad.isfinite().all())
        for k in ("road","land","change"):
            self.assertTrue(torch.equal(net(z,rgb,rgb,k)[0],z))

    def test_segments(self):
        target=torch.zeros(16,15,dtype=torch.bool)
        target[2,:8]=True
        active,coords=vector_targets(target)
        self.assertEqual(int(active.sum()),1)
        self.assertEqual(coords[0,0,:,0].sort().values.tolist(),[0,1])
        self.assertTrue(torch.allclose(coords[0,0,:,1],torch.full((2,),2/7)))
        vector=torch.full((1,5,2,2),-15.)
        vector[0,0,0,0]=15
        vector[0,3,0,0]=15
        self.assertTrue(torch.allclose(line_segments(vector,target.shape)[0,:4],torch.tensor([.5,.5,7.5,.5]),atol=1.e-4))
        self.assertEqual(line_segments(vector, target.shape,1.).size(0),0)
        z=torch.randn(1,11,3,6)
        self.assertTrue(torch.equal(margin(z,6)[0,0]>0,z.argmax(1)[0]==6))
        self.assertEqual(choose("生成地物分类图并突出道路",1),"land")
        with self.assertRaises(ValueError):
            choose("提取建筑工地",1)

    def test_metrics(self):
        t=torch.zeros(64,64,dtype=torch.uint8)
        t[9:33,10:38]=1
        truth=target_info(t,"building")
        r=score([measure(t,truth,"building")])
        self.assertEqual([r["edge1"],r["edge2"],r["iou"],r["angle"]],[1.,1.,1.,1.])
        z=score([measure(t.roll(2,1),truth,"building")])
        self.assertLess(z["edge1"],z["edge2"])
        self.assertEqual(z["edge2"],1)
        mid=np.zeros((32,40),bool)
        mid[16]=True
        pred=mid.copy()
        pred[:,18:23]=False
        self.assertEqual(gap_count(mid,pred),1)
        self.assertEqual(gap_count(mid,np.zeros_like(mid)),0)
        self.assertEqual(gap_count(mid,mid),0)

    def test_geography(self):
        import rasterio as rio
        from rasterio.transform import from_origin
        for crs in ("EPSG:32650",None):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                y=np.zeros((22,22),np.uint8)
                y[4:19,4:19]=1
                y[8:11,8:11]=255
                with rio.open(folder/"map.tif","w",driver="GTiff",width=22,height=22,count=1,
                              dtype="uint8",nodata=255,crs=crs,transform=from_origin(500000,3100000,2,2)) as f:
                    f.write(y,1)
                data=export(folder,"road",[[.5,.5,7.5,.5,.9]],["bg","road"])
                def geom(k):
                    doc=json.loads((folder/data[k]["file"]).read_text())
                    self.assertEqual(len(doc["features"]),1)
                    return doc["features"][0]["geometry"]["coordinates"]
                self.assertEqual(len(geom("polygons")),2)
                line=geom("segments")
                if crs:
                    self.assertAlmostEqual(line[0][0],117.,places=4)
                else:
                    self.assertEqual(line,[[.5,.5],[7.5,.5]])
                    self.assertTrue((folder/"polygons.svg").exists())


if __name__=="__main__":
    unittest.main()
