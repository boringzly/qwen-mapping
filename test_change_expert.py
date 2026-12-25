import random
import unittest

import numpy as np
import torch

from qwen_rs.change_expert import ChangeDecoder, packed_pair, predict
from scripts import change_expert as exp


class ChangeExpertTest(unittest.TestCase):
    def test_native_crop(self):
        y = np.zeros((1024,1024),np.uint8)
        y[0,-1] = 1
        z = np.zeros((2,32,128,128),np.float16)
        z[:,0] = np.arange(128)[:,None]
        z[:,1] = np.arange(128)[None,:]
        x = np.zeros((2,1024,1024,3),np.uint8)
        x[:,:,:,:2] = z[:,:2].transpose(0,2,3,1).repeat(8,1).repeat(8,2)
        x[:,0,-1,2] = 1
        mass = set()
        for i in range(8):
            a,b,c = exp.crop(x,z,y,random.Random(i))
            self.assertEqual(c.shape,(512,512))
            mass.add(int(c.sum()))
            np.testing.assert_array_equal(a[:,::8,::8,:2],b[:,:2].transpose(0,2,3,1))
            np.testing.assert_array_equal(c,a[0,:,:,2])
        self.assertEqual(mass,{0,1})

    def test_exchange(self):
        x = torch.randint(256,(2,2,64,96,3),dtype=torch.uint8)
        z = torch.randn(2,2,32,8,12)
        net = ChangeDecoder().eval()
        with torch.no_grad():
            a = net(packed_pair(x,z))
            b = net(packed_pair(x.flip(1),z.flip(1)))
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertEqual(predict(net,x).shape,(2,64,96))
            self.assertTrue(torch.equal(packed_pair(x),packed_pair(x,z*0)))
            self.assertFalse(torch.equal(a,net(packed_pair(x))))

    def test_matched_step(self):
        x = torch.randint(256,(2,2,64,64,3),dtype=torch.uint8)
        z = torch.zeros(2,2,32,8,8)
        y = torch.zeros(2,64,64,dtype=torch.uint8)
        nets,opts = exp.initialize()
        for step in [1,2]:
            loss = exp.update(nets,opts,(x,z,y),step)
            self.assertTrue(np.isfinite(loss["rgb"]))
            self.assertEqual(loss["rgb"],loss["rgb_vae"])
            y[0,31:34,30:32] = 1
        with self.assertRaises(ValueError):
            packed_pair(x,z[...,:7])
        with self.assertRaises(ValueError):
            packed_pair(x,z+float("nan"))

    def test_validation_isolation(self):
        with self.assertRaises(ValueError):
            exp.Pairs([dict(split="val",task="change",dataset="cd")],{},0)
        rows = [dict(images=[str(i)],size=[512,512]) for i in range(73)]
        ids = [i for p in range(exp.PARTS) for _,idx in exp.chunks(rows,p) for i in idx]
        self.assertEqual(sorted(ids),list(range(73)))
        y = np.array([[0,1],[1,0]],dtype=np.uint8)
        c = exp.count(np.array([[True,False],[True,False]]),y)
        self.assertEqual(c,[1,1,1,2,4])
        rows[0]["size"] = [2,2]
        r = dict(i=0,key=exp.key(rows[0]),counts={k:list(c) for k in exp.ARMS})
        data = dict(records=[r],inference="abc")
        exp.validate_chunk(data,[0],rows,"abc")
        for digest,idx in [("other",[0]),("abc",[1]),("abc",[])]:
            with self.assertRaises(ValueError):
                exp.validate_chunk(data,idx,rows,digest)
        r["counts"]["rgb"][1] = 3
        with self.assertRaises(ValueError):
            exp.validate_chunk(data,[0],rows,"abc")


if __name__=="__main__":
    unittest.main()
