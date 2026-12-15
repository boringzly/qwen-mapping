import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen2VLImageProcessor

import pixels
import prepare
import wind


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_patch_layout(self):
        # Match the image processor used by Qwen3-VL, including merge-block order.
        v = pixels.load_visual(None)
        rgb = np.random.default_rng(42).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        processor = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2,
            image_mean=[.5]*3, image_std=[.5]*3, do_resize=False)
        expected = processor(images=[Image.fromarray(rgb)], return_tensors="pt").pixel_values
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()/127.5-1
        tokens = pixels.patchify(x, v.config)
        torch.testing.assert_close(tokens, expected)
        layout = pixels.unmerge(tokens[:, :1], 1, 4, 6, 2)
        torch.testing.assert_close(layout, x[:, :1, ::16, ::16])

    def test_loader_and_change(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            visual = pixels.load_visual(None)
            (p/"config.json").write_text(json.dumps(dict(model_type="qwen3_vl",
                vision_config=visual.config.to_dict())), encoding="utf8")
            (p/"preprocessor_config.json").write_text(json.dumps(dict(image_mean=[.5]*3,
                image_std=[.5]*3)), encoding="utf8")
            save_file({"model.visual."+k: v for k, v in visual.state_dict().items()}, str(p/"model.safetensors"))
            other = pixels.load_visual(p)
            x = torch.randn(2, 2, 3, 64, 96)
            f = pixels.features(visual, x)
            self.assertEqual(f.shape, (2, 128, 4, 6))
            torch.testing.assert_close(f, pixels.features(other, x.flip(1)))
            torch.testing.assert_close(f[1:], pixels.features(other, x[1:]))
            self.assertFalse(f.requires_grad)

    def test_teacher(self):
        z = torch.randn(2, 1, 6, 4, requires_grad=True)
        y = torch.zeros_like(z)
        a = pixels.objective(z, y)
        b = pixels.objective(z, y, torch.full_like(y, .75), .3)
        grad_a = torch.autograd.grad(a, z)[0]
        grad_b = torch.autograd.grad(b, z)[0]
        self.assertTrue(torch.isfinite(grad_b).all())
        self.assertGreater(b.item(), a.item())
        self.assertFalse(torch.allclose(grad_a, grad_b))

    def test_grouping(self):
        split = prepare.assign({str(i): str(i//4) for i in range(120)})
        self.assertEqual([list(split.values()).count(k) for k in prepare.SPLITS], [96, 12, 12])
        for start in range(0, 120, 4):
            self.assertEqual(len({split[str(i)] for i in range(start, start+4)}), 1)

    def test_wind(self):
        row = dict(size=[512, 512], images=["a.png"],
                   boxes=[dict(xyxy=[64, 128, 256, 512], truncated=True)])
        result = prepare.swift_row(row)["messages"][-1]["content"]
        self.assertEqual(json.loads(result)[0]["bbox_2d"], [125, 250, 500, 1000])
        self.assertEqual(wind.score({"a": row}, {"a": result})["f1_50"], 1)
        self.assertEqual(wind.score({"a": row}, {"a": json.dumps(json.loads(result)*2)})["fp"], 1)
        self.assertEqual(wind.score({"a": row}, {"a": "bad"})["fn"], 1)
        self.assertEqual(wind.score({"a": {**row, "boxes": []}}, {"a": result})["empty_image_error"], 1)
        with self.assertRaises(ValueError):
            wind.score({"a": row}, {})

    def test_demo(self):
        root = Path("data/demo")
        if not (root/"summary.json").exists():
            self.skipTest("no trial data")
        for task in json.loads((root/"summary.json").read_text(encoding="utf8")):
            seen = set()
            for s in prepare.SPLITS:
                path = root/f"{task}_{s}.jsonl"
                rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
                groups = {r["group"] for r in rows}
                self.assertFalse(groups & seen)
                seen.update(groups)
                for row in rows:
                    for image in row["images"]:
                        with Image.open(root/image) as im:
                            self.assertEqual(list(im.size), row["size"])
                    if "mask" in row:
                        with Image.open(root/row["mask"]) as m:
                            self.assertEqual(m.histogram()[row["foreground"]], row["foreground_pixels"])
                if task == "wind":
                    swift = [json.loads(x) for x in (root/f"swift_{s}.jsonl").read_text(encoding="utf8").splitlines()]
                    self.assertEqual(swift, [prepare.swift_row(r, s != "test") for r in rows])
                    truth = {r["id"]:r for r in rows}
                    ref = {k:prepare.swift_row(r)["messages"][-1]["content"] for k, r in truth.items()}
                    score = wind.score(truth, ref)
                    self.assertEqual(score["fn"] + score["fp"] + score["invalid_json_or_schema"], 0)


if __name__ == "__main__":
    unittest.main()
