import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from qwen_rs.raster import RasterHead,transition_loss
from qwen_rs.raster_predict import generate,windows,output_map
from scripts.raster_geometry import geometry,summarize
from scripts.raster_scores import counts,aggregate,changes,binary_counts


class RasterTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(22)

    def test_flow(self):
        net=RasterHead("categorical")
        direct=RasterHead("onepass")
        direct.load_state_dict(net.state_dict())
        for k in (11,2):
            rgb=torch.rand(1,3,61,67)
            features=torch.randn(1,64,16,17)
            prior=torch.randn(1,1,61,67) if k==2 else torch.randn(1,11,16,17)
            x=net.condition(prior,features,rgb)
            init,first=net.sample(x)
            self.assertTrue(torch.equal(init,x[1]) and torch.equal(first,init))
            self.assertEqual(net.objective(x,torch.full((1,61,67),255),geometry=True,rollout=True).item(),0)
            y=torch.randint(k,(1,61,67))
            y[:,:2]=255
            net.objective(x,y,geometry=True,rollout=True).backward()
            head=net.out[int(k==2)]
            self.assertGreater(head.weight.grad.abs().sum().item(),0)
            nn.init.normal_(head.weight,std=.05)
            rng=torch.random.get_rng_state()
            end,first=net.sample(x)
            self.assertTrue(torch.equal(end,net.sample(x)[0]))
            self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
            self.assertTrue(torch.equal(first,net.sample(x,1)[0]))
            self.assertFalse(torch.equal(first,end))
            control=direct.sample(direct.condition(prior,features,rgb))
            self.assertTrue(torch.equal(*control))
            self.assertEqual(end.shape,(1,k,61,67))

    def test_whole(self):
        y=torch.zeros((19,23),dtype=torch.long)
        y[3:15,3:16]=5
        y[6:9,:]=6
        a=torch.nn.functional.one_hot(y,11).permute(2,0,1)[None].float()
        self.assertEqual(transition_loss(a,y[None],(y!=255)[None]).item(),0.)
        self.assertGreater(transition_loss(a.roll(2,-1),y[None],(y!=255)[None]),0)
        y[0,:]=255
        p=y.masked_fill(y==255,2)
        self.assertEqual(aggregate([counts(y,p)])["seven"],[1.,1.,2])
        self.assertEqual(summarize([geometry(y,p,True)])["center"],[1.])
        z=(y==6).long()
        self.assertEqual(changes([binary_counts(z,z)])["cd"],1.)
        self.assertEqual(summarize([geometry(z,z,False)])["all"],[1.,1.])
        zero=torch.zeros(1,1,19,23)
        self.assertTrue(output_map(dict(task="change",output=zero),y.shape).all())

    def test_tiles(self):
        for h,w in ((500,500),(513,1601),(1700,2321),(1,1)):
            seen=np.zeros((h,w),np.uint8)
            for (a,b,c,d),(u,v,x,y) in windows(h,w):
                self.assertTrue(u<=a<b<=v and x<=c<d<=y and max(v-u,y-x)<=1024)
                seen[a:b,c:d]+=1
            self.assertTrue((seen==1).all())

    def test_geotiff(self):
        import rasterio as rio
        from rasterio.transform import from_origin
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)
            def write(n,x):
                with rio.open(path/n,"w",driver="GTiff",width=1051,height=153,count=3,dtype="uint8",
                              crs="EPSG:32650",transform=from_origin(x,3120000,2,2),nodata=0) as f:
                    a=np.full((3,153,1051),88,np.uint8)
                    a[:,0]=0
                    f.write(a)
            write("a.tif",400000)
            def fake(images,native,prompt):
                task="segment" if len(native)==1 else "change"
                z=torch.zeros(1,11 if task=="segment" else 2,*native.shape[-2:])
                z[:,1]=1
                return dict(task=task,output=z[:,:1],raster=z,raster_first=z)
            args=SimpleNamespace(images=[path/"a.tif"],prompt="生成地物分类图",map_steps=4,out=path/"land")
            meta=dict(tuning=dict(label_head="categorical"))
            for task in ("land","change"):
                if task=="change":
                    args.images*=2
                    args.out=path/task
                generate(fake,args,meta,128,torch.device("cpu"),{})
                with rio.open(args.out/"map.tif") as ds:
                    self.assertEqual(ds.crs.to_epsg(),32650)
                    self.assertEqual(ds.transform,from_origin(400000,3120000,2,2))
                    self.assertTrue((ds.read(1)[0]==255).all())
                    self.assertTrue((ds.read(1)[1:]==1).all())
                result=json.loads((args.out/"result.json").read_text())
                self.assertEqual(result["legend"][1]["pixels"],152*1051)
            write("b.tif",400001)
            args.images[1]=path/"b.tif"
            with self.assertRaises(ValueError):
                generate(fake,args,meta,128,torch.device("cpu"),{})


if __name__=="__main__":
    unittest.main()
