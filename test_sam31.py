import unittest

import numpy as np
import torch

from scripts.sam31 import Sam31, VARIANTS, combine, concept, normalized_box, novel_buildings


class ImageProcessorStub:
    def __init__(self):
        self.calls = []

    def set_image(self, image):
        return {"rgb":np.asarray(image)}

    def set_text_prompt(self, prompt, state):
        self.calls.append(prompt)
        state["text"] = prompt
        mask = torch.from_numpy(state["rgb"][:,:,0] > 0)
        state["masks"] = mask[None,None]
        state["scores"] = torch.tensor([.95])
        return state

    def reset_all_prompts(self, state):
        image = state["rgb"]
        state.clear()
        state["rgb"] = image

    def add_geometric_prompt(self, box, label, state):
        if set(state) != {"rgb"} or not label:
            raise AssertionError("Leaked language or previous box")
        self.calls.append(box)
        state["masks"] = torch.empty((0,1,*state["rgb"].shape[:2]),dtype=torch.bool)
        state["scores"] = torch.empty(0)
        return state


class Sam31Tests(unittest.TestCase):
    def setUp(self):
        self.net = Sam31.__new__(Sam31)
        self.net.proc = ImageProcessorStub()

    def test_language_and_geometry(self):
        self.assertEqual(concept("提取水域",1),"water")
        self.assertEqual(concept("识别两期变化",2),"building")
        for p in ("提取耕地与林地","提取机场"):
            with self.assertRaises(ValueError):
                concept(p,1)
        self.assertEqual(normalized_box((2,1,14,5),16,8),[.5,.375,.75,.5])

    def test_date_symmetry_translation_and_speckles(self):
        a,b = np.zeros((2,24,24),bool)
        a[1:7,1:7] = b[3:9,3:9] = True
        b[18:21,1:4] = True
        self.assertFalse(novel_buildings(a,b).any())
        b[14:18,16:20] = True
        result = novel_buildings(a,b)
        self.assertEqual(result.sum(),16)
        np.testing.assert_array_equal(result,novel_buildings(b,a))

    def test_confidence_limits(self):
        z = np.array([[-2.,-1.5,-.4,.35,1.5]])
        edge = z>=0
        text = ~edge
        np.testing.assert_array_equal(combine(z,edge,text,False),[[0,0,1,0,1]])
        np.testing.assert_array_equal(combine(z,edge,text,True),[[0,1,1,1,1]])
        np.testing.assert_array_equal(combine(z,edge,np.zeros_like(edge),False),edge)

    def test_empty_qwen_still_runs_both_dates(self):
        rgb = np.zeros((32,32,3),np.uint8)
        after = rgb.copy()
        after[5:10,5:10] = 1
        z = np.full(rgb.shape[:2],-1.)
        masks,stats = self.net.infer(z,[rgb,after],"检测变化")
        self.assertEqual(self.net.proc.calls,["building","building"])
        self.assertEqual(stats["concept_nonempty"],1)
        self.assertEqual(set(masks),set(VARIANTS))
        self.assertEqual(masks["fused"].sum(),25)
        self.assertFalse(masks["edge"].any())

    def test_disjoint_prompts_and_empty_box_result(self):
        z = np.full((32,48),-2.)
        z[4:9,5:10] = z[16:20,28:32] = 1.
        rgb = np.zeros((*z.shape,3),np.uint8)
        rgb[1:5,1:5] = 1
        masks,stats = self.net.infer(z,[rgb],"提取林地")
        self.assertEqual(self.net.proc.calls[0],"forest")
        self.assertEqual(len(self.net.proc.calls),3)
        self.assertEqual(stats["accepted"],0)
        self.assertEqual(masks["concept"].sum(),16)
        np.testing.assert_array_equal(masks["object"],z>=0)
