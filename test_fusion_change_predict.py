from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.expert_predict import experts


class FusionDispatch(TestCase):
    def test_native_choices_and_original(self):
        with TemporaryDirectory() as tmp,patch("scripts.fusion_change_predict.proposal") as inference:
            root = Path(tmp)
            for size in (512,1024):
                n = size*size//100
                native = [torch.zeros(3,size,size,dtype=torch.uint8)]*2
                for a,b,chosen in ((0,n,0),(n,0,1),(n,n+1,0),(n+1,0,1),(n+1,n+2,1)):
                    masks = np.zeros((2,size,size),bool)
                    masks[0].flat[:a] = True
                    masks[1].flat[-b:] = b>0
                    inference.return_value = masks[1]
                    Image.fromarray(masks[0].astype(np.uint8)*255).save(root/"mask.png")
                    info = experts({"task":"change"},{"native":native},"检测两期影像的变化区域",root,"auto-fusion")
                    self.assertEqual(info["requested"],"auto-fusion")
                    self.assertEqual((info["route"],info["policy"]),("temporal-fusion","both_open"))
                    self.assertEqual((info["qwen_pixels"],info["expert_pixels"]),(a,b))
                    for key,i in (("original",0),("proposal",1),("selected",chosen)):
                        with Image.open(root/info[key]) as im:
                            np.testing.assert_array_equal(np.asarray(im)>0,masks[i])

    def test_preserve_other_paths(self):
        img = torch.zeros(3,512,512,dtype=torch.uint8)
        with patch("scripts.fusion_change_predict.proposal") as inference,patch(
                "scripts.code_predict.predict",return_value={"selected":"mask-checked.png"}):
            for task,n,text,choice in (("change",2,"提取耕地变化","mask.png"),("change",1,"检测变化","mask.png"),
                                       ("detect",1,"框出风机","boxes"),("segment",1,"提取水体","mask-checked.png")):
                x = experts({"task":task},{"native":[img]*n},text,None,"auto-fusion")
                self.assertEqual(x["selected"],choice)
            inference.assert_not_called()
