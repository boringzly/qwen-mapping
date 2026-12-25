import unittest
from unittest.mock import patch

import torch

from scripts.cpu_adam import serial_adam


class CpuUpdate(unittest.TestCase):
    def setUp(self):
        self.old = torch.get_num_threads()
        torch.set_num_threads(3)
        self.p = torch.nn.Parameter(torch.ones(65536))
        self.opt = torch.optim.AdamW([self.p],lr=.001)
        self.p.grad = torch.ones_like(self.p)

    def tearDown(self):
        torch.set_num_threads(self.old)

    def test_update(self):
        seen = []
        with serial_adam():
            self.opt.step(lambda:seen.append(torch.get_num_threads()))
            self.assertEqual(torch.get_num_threads(),3)
            torch.optim.SGD([self.p],lr=.001).step(lambda:seen.append(torch.get_num_threads()))
        self.assertEqual(seen,[1,3])
        self.assertTrue(torch.isfinite(self.p).all() and (self.p<1).all())

    def test_restore_on_failure(self):
        def fail():
            self.assertEqual(torch.get_num_threads(),1)
            raise RuntimeError("injected error")
        with self.assertRaisesRegex(RuntimeError,"injected error"):
            with serial_adam():
                self.opt.step(fail)
        self.assertEqual(torch.get_num_threads(),3)

    def test_no_gpu_hook(self):
        with patch("torch.cuda.is_available",return_value=True),self.assertRaises(ValueError):
            with serial_adam():
                self.fail("Cannot adjust GPU training")
