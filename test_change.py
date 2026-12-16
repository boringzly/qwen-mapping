import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

from qwen_rs.runtime import evaluate
from scripts.index_change import decode, inventory
from scripts.prepare_change import blank, filter_rows, instruction, keys, pick, prepare, read, replay_with_pairs


def sample(i, a, b, pixels=1):
    return dict(index=i, name=f"{i:08d}_tile{i}.tif", hashes=[a, b],
                label_hash=str(pixels), pixels=pixels, size=[8, 8])


class ChangeDataTests(unittest.TestCase):
    def test_missing_label_is_not_a_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "1_scene.tif"
            for side in ("A", "B", "label"):
                (root/side).mkdir()
            for side in ("A", "B"):
                Image.new("RGB", (8, 8), "red" if side == "A" else "blue").save(root/side/name)
            with self.assertRaises(ValueError):
                inventory(root)
            Image.new("L", (8, 8)).save(root/"label"/name)
            (root/"label"/"Thumbs.db").touch()
            self.assertEqual(inventory(root), [name])
            self.assertEqual(decode(root, name)[0]["pixels"], 0)
            for size, value in [((8, 8), 2), ((4, 4), 255)]:
                Image.new("L", size, value).save(root/"label"/name)
                with self.assertRaises(ValueError):
                    decode(root, name)

    def test_shared_date_reversal_conflict_blank_and_original_id(self):
        val = sample(99, "v1", "v2")
        rows = [sample(0, "train", "v1"), sample(1, "x", "y"), sample(2, "y", "x", 0),
                sample(3, "a", "b"), sample(4, "b", "a"), sample(5, "c", "c"),
                sample(6, "d", next(iter(blank(8, 8)))), sample(7, "e", "f")]
        rows[7]["name"] = "00000007_tile99.tif"
        stats = Counter()
        self.assertEqual(list(filter_rows(rows, "train", keys(val, "val"), stats)), [rows[3]])
        self.assertEqual(stats, dict(positive=1, conflicting_labels=2, reserved=2, repeat=1,
                                     blank_or_identical=2))

    def test_label_never_selects_prompt(self):
        rows = [sample(i, f"a{i}", f"b{i}", i % 2) for i in range(8)]
        self.assertEqual(pick(rows, 1, 2), rows[:3])
        with self.assertRaises(ValueError):
            pick(rows, 0, 5)
        self.assertEqual(instruction(rows[0], "train", "train", 3)["instruction"],
                         instruction(rows[1], "train", "train", 3)["instruction"])
        self.assertEqual(instruction(rows[0], "val", "val")["instruction"],
                         instruction(rows[1], "val", "val")["instruction"])

    def test_full_manifest_reserves_external_and_old_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, index, out = [Path(tmp)/name for name in ("old", "index", "out")]
            (base/"assets").mkdir(parents=True)
            for split in ("train", "val"):
                (base/f"instructions_{split}.jsonl").write_text("")
                (base/f"{split}.jsonl").write_text(json.dumps(dict(task="segment", hashes=[split])))
            batches = dict(positive=[sample(0, "x", "y")], negative=[sample(0, "w", "z", 0)],
                           val=[sample(0, "v1", "v2"), sample(1, "x", "other")],
                           train=[sample(0, "a", "b"), sample(1, "s", "val"),
                                  sample(2, "v2", "t"), sample(3, "e", "f", 0)])
            for split, rows in batches.items():
                block = index/split/"000000"
                block.mkdir(parents=True)
                for r in rows:
                    r["name"] = f'0000000{r["index"]}_{split}_{r["index"]}.tif'
                (block/"rows.jsonl").write_text("\n".join(map(json.dumps, rows)))
            (index/"complete.json").write_text(json.dumps({k: len(v) for k, v in batches.items()}))
            prepare(base, index, out, val_count=None, full=True, baseline=False)
            for split, n in [("test", 2), ("train", 2), ("val", 1)]:
                rows = list(read(out/f"instructions_{split}.jsonl"))
                self.assertEqual(len(rows), n)
                self.assertTrue(all(r["split"] == split for r in rows))

    def test_pilot_replay_restores_class_pairs_at_fixed_quotas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = [dict(source_id="a", dataset=3, category=i, task="segment") for i in (2, 3)]
            (root/"instructions_train.jsonl").write_text("\n".join(map(json.dumps, source)))
            other = dict(task="detect", dataset=12)
            replay = [other, source[0], {**source[0], "source_id": "b"}]
            self.assertEqual(replay_with_pairs(root, replay), [other, *source])
            with self.assertRaises(ValueError):
                replay_with_pairs(root, replay[:-1])

    def test_mask_rates_exclude_ignored_pixels_and_separate_positive_iou(self):
        class Fixed(torch.nn.Module):
            def forward(self, x, prompt):
                return dict(task="change", output=x)

        def record(output, truth):
            return dict(images=torch.tensor(output).float().reshape(1, 1, 2, 2),
                        target=torch.tensor(truth).reshape(1, 1, 2, 2), prompt="找出变化",
                        size=(2, 2), task="change", variant="default", source="cd")

        samples = [record([1, 1, -1, -1], [1, 0, 0, 0]),
                   record([1, 1, -1, -1], [-1, 0, 0, 0]),
                   record([-1]*4, [0]*4)]
        report = evaluate(Fixed(), samples, torch.device("cpu"), .3)
        row = report["metrics"]["change/default"]
        self.assertEqual(row, report["by_source"]["change/default/cd"])
        self.assertAlmostEqual(row["positive_only_iou"], 1/2)
        self.assertAlmostEqual(row["foreground_iou"], 1/3)
        self.assertAlmostEqual(row["empty_image_error_rate"], 1/2)
        self.assertAlmostEqual(row["empty_false_pixel_rate"], 1/7)
        self.assertEqual(report["change_by_area"]["cd/empty"]["fp_ge_1pct"], 1)
        self.assertEqual(report["change_by_area"]["cd/gt_1pct"]["tp"], 1)
