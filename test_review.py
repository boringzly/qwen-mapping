import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts.night import checksum
from scripts.review_cases import mask_uri, matched_boxes
from scripts.review_feedback import separate, process


class ReviewTests(unittest.TestCase):
    def test_mask_roundtrip_and_one_to_one_match(self):
        pixels = np.array([[0, 127, 255], [30, 5, 10]])
        buf = base64.b64decode(mask_uri(pixels).split(",")[1])
        with Image.open(BytesIO(buf)) as im:
            np.testing.assert_array_equal(np.array(im), pixels)
        boxes = [[0, 1, 8, 9], [9, 9, 14, 14]]
        pred = [{"xyxy": v} for v in (boxes[1], boxes[1], boxes[0])]
        self.assertEqual(matched_boxes(pred, boxes), {0: 1, 2: 0})
        self.assertFalse(matched_boxes([], boxes))
        self.assertFalse(matched_boxes(pred, []))

    def setUp(self):
        self.index = [dict(id=str(i), key=f"{i:02x}", mode="train" if i < 4 else "legacy",
                           split="train" if i < 4 else "val") for i in range(5)]
        self.models = {"adaptive": "x", "replay": "y"}
        def vote(i):
            a, b = ("replay", "adaptive") if i % 2 else ("adaptive", "replay")
            return dict(a=a, b=b, shaA=self.models[a], shaB=self.models[b], blind=True, vote="A 更好")
        self.notes = {r["key"]: dict(grade="可用", prefs=[vote(i)]) for i, r in enumerate(self.index)}

    def test_validation_never_used_for_candidates(self):
        self.notes["02"]["tags"] = ["类别错标"]
        self.notes["03"]["prefs"][0]["blind"] = False
        self.notes["04"]["split"] = "train"
        result = separate(dict(records=self.notes), self.index, self.models)
        self.assertEqual([r["id"] for r in result["val-analysis"]], ["4"])
        winners = [(r["id"], r["chosen"]) for r in result["train-preference-candidates"]]
        self.assertEqual(winners, [("0", "adaptive"), ("1", "replay")])
        for r in self.notes.values():
            r["grade"] = "建议剔除"
        self.assertFalse(separate(dict(records=self.notes), self.index, self.models)["train-preference-candidates"])

    def test_blind_identity_and_digests_checked(self):
        with self.assertRaisesRegex(ValueError, "Unknown case"):
            separate(dict(records={"ff": {}}), self.index, self.models)
        p = self.notes["00"]["prefs"][0]
        p["shaA"] = "changed"
        with self.assertRaisesRegex(ValueError, "Weight mismatch"):
            separate(dict(records=self.notes), self.index, self.models)
        p.update(a="replay", b="adaptive", shaA="y", shaB="x")
        with self.assertRaisesRegex(ValueError, "blind assignment"):
            separate(dict(records=self.notes), self.index, self.models)

    def test_export_version_and_no_source_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            index = cache/"index.json"
            index.write_text(json.dumps(self.index))
            sha = checksum(index)
            payload, dest = cache/"export.json", cache/"audit"
            data = dict(version=1, inventory="other", records={"04": dict(grade="需复核")})
            payload.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Wrong review"):
                process(payload, cache, dest)
            data["inventory"] = sha
            payload.write_text(json.dumps(data))
            process(payload, cache, dest)
            self.assertEqual(checksum(index), sha)
            self.assertEqual((dest/"train-quality.jsonl").stat().st_size, 0)
            self.assertEqual(json.loads((dest/"val-analysis.jsonl").read_text(encoding="utf8"))["id"], "4")
            with self.assertRaises(FileExistsError):
                process(payload, cache, dest)
