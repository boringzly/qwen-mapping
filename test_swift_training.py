"""End-to-end MS-SWIFT check on small generated arrays. No download required."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file


@unittest.skipUnless(importlib.util.find_spec("swift"), "Install requirements-swift.txt")
class TrainerTest(unittest.TestCase):
    def test_joint_step_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val", "test"):
                a, b, m, second_mask = [split+s+".png" for s in ("a", "b", "m", "q")]
                img = np.zeros((64, 64, 3), dtype=np.uint8)
                img[8:32, 8:32, 1] = 255
                Image.fromarray(img).save(root/a)
                Image.fromarray(np.flip(img, 1)).save(root/b)
                Image.fromarray(img[:, :, 1]).save(root/m)
                Image.fromarray(np.flip(img[:, :, 1], 1)).save(root/second_mask)
                base = dict(size=[64, 64], group=split, split=split)
                rows = [
                    dict(base, id="s", task="segment", dataset="land-cover-v2", instruction="提取绿色区域",
                         images=[a], mask=m, foreground=255, category="green"),
                    dict(base, id="s2", task="segment", dataset="land-cover-v2", instruction="提取第二种目标",
                         images=[a], mask=second_mask, foreground=255, category="other"),
                    dict(base, id="c", task="change", instruction="标记消失的区域",
                         images=[a, b], mask=m, foreground=255),
                    dict(base, id="d", task="detect", instruction="框出绿色方块",
                         images=[a], boxes=[{"xyxy": [8, 8, 32, 32]}]),
                ]
                (root/f"instructions_{split}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in rows), encoding="utf8")

            def train(name, epochs, *args):
                cmd = [sys.executable, str(Path(__file__).with_name("mapping.py")), "train",
                       "--smoke", "moe", "--size", "64", "--expert-layers", "1",
                       "--vision-layers", "1", "--vision-lr", "1e-5", "--balance-sources",
                       "--multiscale", "--pair-queries", "--pair-weight", ".25",
                       "--local-match", "--detail-gate", "--presence-weight", ".15",
                       "--native-fusion", "--native-lr", ".0004", "--focus-weight", ".25",
                       "--adaptive-fusion", "--small-head",
                       "--contour-refine", "--temporal-align", "--mask-refine",
                       "--change-rescue", ".08", "--change-guard", ".015",
                       "--zoom-land", "--zoom-change", "--empty-guard", ".04", "--tile-overlap", ".25",
                       "--seg-focus", ".25", "--change-focus", ".25", "--hard-background", ".1",
                       "--land-ranking", ".5", "--parcel-positive", "12",
                       "--land-d4", "--date-jitter", "--land-exclusion", ".25",
                       "--land-contour", ".15", "--land-sides", ".3", "--change-tversky", ".25",
                       "--box-iou-weight", "1", "--center-pos-weight", "2", "--save-steps", "3",
                       "--epochs", str(epochs), "--accumulate", "1", "--data", tmp,
                       "--out", str(root/name), *args]
                env = dict(os.environ, HF_HUB_OFFLINE="1", USE_SWIFT_V5="0", OMP_NUM_THREADS="2")
                proc = subprocess.run(cmd, env=env, capture_output=True, timeout=240)
                self.assertEqual(proc.returncode, 0, (proc.stdout+proc.stderr)[-3000:])
                return load_file(str(root/name/"final"/"rs.safetensors"))

            # Resume in the middle of the same schedule, before the cosine LR reaches zero.
            reference = train("run1", 2)
            meta = json.loads((root/"run1"/"final"/"rs.json").read_text(encoding="utf8"))
            for key, value in dict(seg_focus=.25, change_focus=.25, hard_background=.1,
                                   land_ranking=.5, parcel_positive=12., land_d4=True, date_jitter=True,
                                   land_exclusion=.25, land_contour=.15, land_sides=.3, change_tversky=.25,
                                   change_rescue=.08, change_guard=.015, zoom_change=True, zoom_land=True,
                                   empty_guard=.04, tile_overlap=.25).items():
                self.assertEqual(meta[key], value)
            first = load_file(str(root/"run1"/"checkpoint-3"/"rs.safetensors"))
            opt = torch.load(root/"run1"/"checkpoint-3"/"optimizer.pt", weights_only=True, map_location="cpu")
            self.assertEqual({g["initial_lr"] for g in opt["param_groups"]}, {2e-4, 1e-5, 4e-4})
            self.assertTrue(any(v.count_nonzero() for k, v in first.items() if k.endswith("v_proj.up.weight")))
            second = train("run2", 2, "--resume", str(root/"run1"/"checkpoint-3"))
            self.assertTrue((root/"run2"/"checkpoint-6"/"trainer_state.json").exists())
            for part in ["heads.segment.", "heads.change.", "heads.detect.", "router.",
                         "layers.1.mlp.experts.", "v_proj.up.weight", "visual.blocks.1.", "pyramid.gate",
                         "local_match.delta.", "detail_gate.out.", "presence.score.", "native_fusion.stem.",
                         "adaptive_fusion.instruction.", "small_head.refine.", "contour_refine.delta.",
                         "temporal_align.delta.", "mask_refine.delta.segment.", "mask_refine.delta.change."]:
                self.assertTrue(any(not torch.equal(v, second[k]) for k, v in first.items() if part in k), part)
            self.assertTrue(all(torch.equal(v, second[k]) for k, v in first.items() if "layers.0.mlp.experts." in k))
            self.assertTrue(all(torch.equal(v, second[k]) for k, v in first.items() if "visual.blocks.0." in k))
            torch.testing.assert_close(reference, second, rtol=1e-5, atol=1e-6)
            path = root/"trainm.png"
            with Image.open(root/"traina.png") as rgb:
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            index = {"traina.png": dict(image="traina.png", path=path.name, rgb=digest,
                                        sha=hashlib.sha256(path.read_bytes()).hexdigest())}
            (root/"nir.json").write_text(json.dumps(index))
            spectral = train("nir", 1, "--nir-mode", "distill", "--nir-index", str(root/"nir.json"),
                             "--init-from", str(root/"run1"/"final"))
            self.assertTrue(spectral["spectral.grid.weight"].count_nonzero())


if __name__ == "__main__":
    unittest.main()
