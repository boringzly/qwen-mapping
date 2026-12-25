"""Exercise the complete paired evaluator on synthetic fixtures without loading a model."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import map_arbitration as study


class PairedTrial(TestCase):
    def test_fixed_panel(self):
        rows,images,refs = [],{},{}
        for i in range(500):
            code = np.zeros((16,16),np.uint8)
            labels = (1+2*(i%5),2+2*(i%5))
            if i<400:
                code[2:7,2:7],code[9:14,9:14] = labels
            code[0] = 255
            refs[i] = code
            for label in labels:
                rows.append(dict(images=[str(i)],group=i%79,foreground=label,
                                 instruction=study.LABELS[label],mask=i))
            blank = np.zeros_like(code)
            images[study.key(rows[-1])] = dict(qwen=blank,joint=blank,vae=np.where(code==255,0,code))

        def logits(j,r,_):
            correct = refs[j//2]==r["foreground"]
            return np.where(correct,1.,-1.),~correct,"segment"

        with patch.object(study.reg,"read_prediction",logits), patch.object(study,"guard"), \
                patch.object(study,"target",lambda _,r:refs[r["mask"]]):
            data = study.compare(rows,images.__getitem__,{},1000)
        self.assertEqual(len(data["effects"]),9)
        self.assertEqual(data["rows"]["vote"]["seven"],[0.,0.])
        self.assertEqual(data["rows"]["ask"]["seven"],[1.,1.])
        self.assertEqual(data["edits"]["ask"]["corrected"],800*25)
        self.assertEqual(data["edits"]["ask"]["damaged"],0)
        self.assertEqual(data["edits"]["ask_sam"]["split_errors"],800*25)
        self.assertEqual(data["edits"]["ask"]["conflict"],0)
