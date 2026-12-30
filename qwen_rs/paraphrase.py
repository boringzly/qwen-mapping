"""Additional training-only instructions with the same annotated spatial target."""
from hashlib import sha256

import torch

from .landcover import LABELS, check_schema

TEMPLATES = ("找出影像中所有的{}。","请绘制{}的分布掩膜。","哪些地方是{}？给出掩膜。",
             "把图上的{}完整圈出来。","对{}进行像素级分割。","提取图中{}所在的位置。")


def attach(sample,rows,synonyms):
    if len(rows) not in (1,2) or (len(rows)==2)!=("paired_prompt" in sample):
        raise ValueError("Missing paired instruction")
    for r in rows:
        check_schema(r)
        if r["dataset"]!="land-cover-v2" or r["images"]!=rows[0]["images"] or r["mask"]!=rows[0]["mask"]:
            raise ValueError("Mismatched training targets")
    sample["class_targets"] = torch.tensor([r["foreground"] for r in rows],dtype=torch.long)
    if synonyms:
        for key,row in zip(("prompt","paired_prompt"),rows):
            h = sha256(("syn-v1/"+row["id"]).encode()).digest()
            text = TEMPLATES[h[0]%len(TEMPLATES)].format(LABELS[row["foreground"]])
            original = sample[key]
            if text==original:
                raise ValueError("Expected different paraphrases")
            sample[key],sample["alt_"+key] = (text,original) if h[1]%2 else (original,text)


def supervision_digest(prefix,path):
    """Only the original ordered prefix may consult its training-time auxiliary maps."""
    import json
    from .map_supervision import digest
    if not prefix:
        return digest(path)
    if prefix.resolve().parent==path.resolve().parent:
        raise ValueError("Expected an expanded training directory")
    with prefix.open("rb") as old,path.open("rb") as new:
        for line in old:
            if new.readline()!=line:
                raise ValueError("Changed teacher split")
        count = 0
        for line in new:
            r = json.loads(line)
            if (r["split"],r["task"],r["dataset"])!=("train","change","cd-extension"):
                raise ValueError("Unexpected appended supervision")
            count+=1
        if not count:
            raise ValueError("Empty extension")
    return digest(prefix)
