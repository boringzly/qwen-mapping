import unittest
from scripts.grass_pairs import select, swap, LABELS


class SwapTest(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=str(i),split="train",category=c,query=LABELS[c],foreground=c,
                        instruction="提取"+LABELS[c],group=str(i),images=[str(i)])
                   for i,c in enumerate((4,2,2,2))]
        self.info={i:dict(tile=str(i),classes={c,1},has={1},bare=i==2)
                   for i,c in enumerate((4,2,2,2))}
        self.info[2]["has"]={9}
        self.info[3]["has"]={4}

    def test_control_and_treatment(self):
        self.assertEqual(select(self.rows,self.info,1),[(0,1,2)])
        for j in (1,2):
            x=swap(self.rows,self.info,[(0,j)])
            self.assertEqual([r["images"] for r in x],[r["images"] for r in self.rows])
            self.assertEqual(x[0]["query"],LABELS[2])
            self.assertEqual(x[j]["query"],LABELS[4])
            self.assertEqual(self.rows[j]["query"],LABELS[2])
            self.assertNotEqual(x[j]["id"],self.rows[j]["id"])

    def test_absence_and_split_required(self):
        for i in (3,2):
            if i==2:
                self.rows[i]["split"]="val"
            with self.assertRaises((RuntimeError, ValueError)):
                swap(self.rows,self.info,[(0,i)])
