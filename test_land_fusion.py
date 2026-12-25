import unittest
import numpy as np
import torch
from scripts import land_fusion as fusion
from scripts import qwen_land_cache as cache


class FeatureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.x = torch.rand(2,3,64,64)*2-1
        self.z = torch.randn(2,32,8,8)
        self.q = torch.randn(2,2048,4,4)

    @torch.no_grad()
    def test_frozen_inputs(self):
        nets,_ = fusion.initialize()
        for k,net in nets.items():
            net.eval()
            for n,t in net.state_dict().items():
                torch.testing.assert_close(t,nets["joint"].state_dict()[n],rtol=0,atol=0)
            p = net(self.x,self.z,self.q)
            self.assertEqual(p.shape,(2,11,16,16))
            self.assertEqual(torch.equal(p,net(self.x,self.z*0,self.q)),k=="qwen")
            self.assertEqual(torch.equal(p,net(self.x,self.z,self.q*0)),k=="vae")
            with self.assertRaises(ValueError):
                net(self.x,self.z,self.q[:,:,:3])
            with self.assertRaises(ValueError):
                net(self.x,self.z[:,:,:7],self.q)

    def test_no_feature_leak_through_training(self):
        nets,opts = fusion.initialize()
        labels = torch.randint(0,11,(2,64,64))
        labels[0,:8] = 255
        losses = fusion.update(nets,opts,(self.x,self.z,self.q,labels),1)
        self.assertTrue(np.isfinite(list(losses.values())).all())
        for name,m in nets.items():
            q_weight = m.project[1].weight
            self.assertEqual(bool(q_weight.grad.abs().sum()>0),name!="vae")
            self.assertEqual(bool(m.core[0].weight.grad[:,48:80].abs().sum()>0),name!="qwen")
            self.assertTrue(m.core[0].weight.grad[:,:48].abs().sum()>0)

    def test_cache_is_train_only(self):
        r = dict(task="segment",split="train",dataset="land-cover-v2",size=[512,512],images=["fixture"])
        self.assertEqual(cache.artifact(r).suffix,".npy")
        for change in (dict(split="val"),dict(dataset="other"),dict(size=[768,768]),dict(task="change")):
            with self.assertRaises(ValueError):
                cache.artifact({**r,**change})
        with self.assertRaises(ValueError):
            fusion.Pairs([{**r,"split":"val"}]*9100,{},[0])
        with self.assertRaises(ValueError):
            cache.encode(None,torch.zeros((1,3,256,256)))

    def test_budget(self):
        self.assertEqual(fusion.STEPS,9104)
        self.assertEqual(len(fusion.ARMS),3)
        self.assertEqual(len({sum(p.numel() for p in fusion.Fusion(k).parameters()) for k in fusion.ARMS}),1)
        with self.assertRaises(ValueError):
            fusion.Fusion("undefined")


if __name__=="__main__":
    unittest.main()
