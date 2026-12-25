import copy
import unittest

import torch

from scripts import land_pyramid as study
from scripts.cpu_adam import serial_adam


class PyramidTests(unittest.TestCase):
    def test_objectives(self):
        y = torch.full((2,12,12),255,dtype=torch.uint8)
        z = torch.zeros(2,11,6,6,requires_grad=True)
        for k in study.ARMS:
            loss = study.objective(z,study.detail.histogram(y),k)
            self.assertEqual(loss.item(),0)
            self.assertEqual(torch.autograd.grad(loss,z)[0].abs().sum().item(),0)
        y[:,:,:6],y[:,:,6:] = 1,2
        hist = study.detail.histogram(y)
        fine,edge,focal = [study.objective(z,hist,k) for k in study.ARMS]
        self.assertGreater(edge.item(),fine.item())
        self.assertGreater(focal.item(),edge.item())
        zz = torch.randn_like(z,requires_grad=True)
        reference = study.objective(zz,hist,"edge")
        prob = zz.log_softmax(1)
        one = hist==1
        reference = reference-study.FOCAL*((1-prob.exp()).square()*prob*one).sum()/one.sum()
        actual = study.objective(zz,hist,"focal")
        torch.testing.assert_close(actual,reference)
        torch.testing.assert_close(torch.autograd.grad(actual,zz)[0],torch.autograd.grad(reference,zz)[0])
        mixed = hist*.5+hist.roll(1,1)*.5
        self.assertEqual(study.objective(z,mixed,"edge").item(),study.objective(z,mixed,"focal").item())
        with self.assertRaises(ValueError):
            study.objective(z,hist,"bad")

    def test_feature_and_checkpoint_consistency(self):
        nets,opts = study.initialize()
        x,z,q = torch.randn(2,3,64,64),torch.randn(2,32,8,8),torch.randn(2,2048,4,4)
        y = torch.randint(0,11,(2,64,64),dtype=torch.uint8)
        first = [m(x,z,q) for m in nets.values()]
        self.assertEqual(first[0].shape,(2,11,32,32))
        for cur in first[1:]:
            self.assertTrue(torch.equal(cur,first[0]))
        with serial_adam():
            study.update(nets,opts,(x,z,q,y),1)
            clone,other = study.initialize()
            for k in study.ARMS:
                clone[k].load_state_dict(nets[k].state_dict())
                other[k].load_state_dict(copy.deepcopy(opts[k].state_dict()))
            study.update(nets,opts,(x,z,q,y),2)
            study.update(clone,other,(x,z,q,y),2)
        for k,net in nets.items():
            for key,v in net.state_dict().items():
                torch.testing.assert_close(v,clone[k].state_dict()[key],atol=0,rtol=0)
            net.eval()
            result = net(x,z,q)
            for changed in (net(x,z,q*0),net(x,z*0,q),net(x*0,z,q)):
                self.assertFalse(torch.equal(result,changed))
