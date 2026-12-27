from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.expert_predict import experts, route


class AdditionalReviewTests(TestCase):
    def test_conditional_reviewer(self):
        inputs = {"native":[torch.zeros(3,512,512,dtype=torch.uint8)]*2}
        with TemporaryDirectory() as tmp,patch("scripts.temporal_predict.load_model"),patch(
                "scripts.temporal_predict.proposal") as first,patch("scripts.change_second.proposal") as second:
            for j,(q,a,b,status) in enumerate([(2,0,0,"agree"),(12,0,2,"disagree"),(9,1,3,"agree"),
                    (9,1,0,"disagree"),(9,1,9,"disagree"),(3,3,1,"not_needed"),(0,0,1,"not_needed"),
                    (2622,10,9,"not_needed")]):
                dest = Path(tmp)/str(j)
                dest.mkdir()
                masks = np.zeros((3,512,512),bool)
                for k,n in enumerate((q,a,b)):
                    masks[k].flat[k*3000:k*3000+n] = True
                Image.fromarray(masks[0].astype(np.uint8)*255).save(dest/"mask.png")
                first.return_value,second.return_value = masks[1:]
                second.reset_mock()
                info = experts({"task":"change"},inputs,"检测变化",dest,"auto-review")
                self.assertEqual((info["requested"],info["review"]),("auto-review",status))
                self.assertEqual(second.call_count,int(status!="not_needed"))
                self.assertEqual(info["auto_selected"],"mask.png" if status=="not_needed" else "mask-temporal.png")
                for file,i in (("mask.png",0),(info["selected"],int(status=="agree")),("mask-temporal.png",1)):
                    with Image.open(dest/file) as im:
                        np.testing.assert_array_equal(np.asarray(im)>0,masks[i])
                if second.called:
                    with Image.open(dest/info["review_mask"]) as im:
                        np.testing.assert_array_equal(np.asarray(im)>0,masks[2])
                self.assertNotEqual(info["selected"],"mask-review.png")

    def test_keep_other_tasks_and_restrictions(self):
        img = torch.zeros(3,512,512,dtype=torch.uint8)
        with patch("scripts.code_predict.predict",return_value={"route":"sam-flux-centered","selected":"mask-checked.png"}),patch(
                "scripts.change_second.proposal") as second:
            for task,text,n,expected in [("detect","框出风机",1,"boxes"),("segment","提取水体",1,"mask-checked.png"),
                                         ("change","提取耕地变化",2,"mask.png"),("change","检测变化",1,"mask.png")]:
                info = experts({"task":task},{"native":[img]*n},text,None,"auto-review")
                self.assertEqual(info["selected"],expected)
                self.assertEqual(info["requested"],"auto-review")
                self.assertNotIn("review",info)
                self.assertEqual(route(task,text,(512,512),"auto-review"),route(task,text,(512,512),"auto"))
            second.assert_not_called()
