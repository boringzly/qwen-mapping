from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.expert_predict import experts


class CompactDispatch(TestCase):
    def test_real_files(self):
        with TemporaryDirectory() as tmp,patch("scripts.compact_change_predict.proposals") as mock:
            folder = Path(tmp)
            for size in (512,1024):
                n = size**2//100
                inputs = dict(native=[torch.zeros(3,size,size,dtype=torch.uint8)]*2)
                for a,b,c,k in ((0,1,0,0),(n,1,0,1),(n+1,4,3,2),(n+1,3,3,1),(n+1,0,1,1)):
                    masks = np.zeros((3,size,size),bool)
                    for i,x in enumerate((a,b,c)):
                        masks[i].flat[i:i+x] = True
                    mock.return_value = masks[1:]
                    Image.fromarray(masks[0].astype(np.uint8)*255).save(folder/"mask.png")
                    v = experts(dict(task="change"),inputs,"检测两期影像的变化区域",folder,"auto-compact")
                    self.assertEqual(v["source"],("qwen","joint","match")[k])
                    for f,i in (("original",0),("proposal",1),("reviewer",2),("selected",k)):
                        with Image.open(folder/v[f]) as src:
                            np.testing.assert_array_equal(np.array(src)>0,masks[i])

    def test_unrelated(self):
        img = torch.zeros(3,512,512,dtype=torch.uint8)
        with patch("scripts.compact_change_predict.proposals") as mock,patch(
                "scripts.code_predict.predict",return_value=dict(selected="map.png")):
            for task,n,text,expected in (("detect",1,"框出风机","boxes"),("segment",1,"提取水体","map.png"),
                                         ("change",2,"提取水域变化","mask.png"),("change",1,"变化检测","mask.png")):
                info = experts(dict(task=task),dict(native=[img]*n),text,None,"auto-compact")
                self.assertEqual(info["selected"],expected)
            mock.assert_not_called()
