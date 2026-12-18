import unittest

from scripts.extension_split import aerial_groups, aerial_split, satellite_split
from scripts.scene_data import split_scenes


def scene(k, x):
    return dict(scene=k, image=dict(bounds=[x, 0, x+.5, .5]))


class ExtensionTest(unittest.TestCase):
    def test_transitive_aerial_neighbors_share_split(self):
        names = ["I50H010100", "I50H011101", "I50H012102", "J50I00100100", "J50I00120102"]
        g = aerial_groups(names)
        self.assertEqual(len(set(g.values())), 3)
        self.assertEqual(g[names[0]], g[names[2]])
        self.assertNotEqual(g[names[0]], g[names[3]])
        with self.assertRaises(ValueError):
            aerial_groups(["unrecognized"])

    def test_aerial_coverage(self):
        sheets = {f"{prefix}{2*i:03d}123": set(range(1, 8)) for prefix in ("I50H", "J50I") for i in range(10)}
        split = aerial_split(sheets)
        val = [s for s in split if split[s][0] == "val"]
        self.assertEqual(len(val), 4)
        self.assertEqual({s[:4] for s in val}, {"I50H", "J50I"})
        self.assertEqual(split, aerial_split(dict(reversed(list(sheets.items())))))

    def test_anchored_scenes_and_buffer(self):
        old = {f"old{i}_0_0": scene(f"old{i}_0_0", i*3) for i in range(10)}
        fixed = split_scenes(list(old.values()))
        v = next(k for k in old if fixed[k][0] == "val")
        t = next(k for k in old if fixed[k][0] == "train")
        x = old[v]["image"]["bounds"][0]
        new = {v: old[v], "near_0_0": scene("near_0_0", x+.5005),
               "next_0_0": scene("next_0_0", x+1.001), "train_0_0": scene("train_0_0", old[t]["image"]["bounds"][0])}
        result = satellite_split(old, new)
        self.assertNotIn(v, result)
        self.assertEqual(result["near_0_0"][0], "reserve")
        self.assertEqual(result["near_0_0"], result["next_0_0"])
        self.assertEqual(result["train_0_0"][0], "train")
