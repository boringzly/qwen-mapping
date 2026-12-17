"""Optional wording experiment. Train only the joint model's final routing linear layer."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.model import TASKS
from qwen_rs.runtime import open_checkpoint, save
from scripts.native_experiment import MANIFEST, ROOT, VARIANTS
from scripts.night import EVAL, POOL, atomic, check_val, checksum, parse, read, require
from scripts.wording_probe import rephrase


ALTERNATIVES = {
    "segment": ["能不能给出{}的精细轮廓？", "画出{}分布的范围", "我需要{}的像素级掩膜",
                "将{}区域填色，其他位置保持为空", "只留下{}，背景去掉", "哪里是{}？请沿边缘勾画"],
    "detect": ["每个{}各用一个外接矩形表示", "找全图中的{}，返回每个框的坐标", "把{}的位置逐一框起",
               "用检测框标明{}的位置", "每处{}各画一个方框", "这里有哪些{}？逐个给出矩形范围"],
    "change": ["两期地表有什么不同？请绘制差异范围", "对比前后时相，给出新增或消失的地物区域",
               "把前后发生改变的地方涂上颜色", "请用掩膜表示两个日期之间的地物变动",
               "之前和现在的影像哪里不一样？", "请标注地表变化的像素位置",
               "两张遥感影像里哪些地物变了？", "标绘两幅影像之间的差异", "圈出变化地块",
               "比较两次观测，提取有改动的区域", "这两个时间点的变化在哪儿？", "请勾出所有发生变动的地物"],
}

# Extra prompts are checked once per wording with actual images, never optimized as targets.
HELD = {
    "segment": ["做一张水体二值图", "找出建筑物内部的像元", "给我树冠的外形，按像素描出来",
                "将画面里的稻田抠出来", "把道路覆盖区涂成白色", "水面延伸到了哪里？绘出轮廓",
                "只把大棚的区域染色", "生成一张光伏板分布掩码", "把这片林地分割一下",
                "给所有果园填色", "准确描绘草地的边缘", "这张图中的灌木占了哪些像素？"],
    "change": ["航拍前后，哪些地块有了变动？", "把两次拍摄结果不相同的部分勾出来",
               "生成前后时相的差分掩膜", "对照两张照片，标一下哪里变了", "识别两次成像之间新增和消失的区域",
               "地图更新过的地方请高亮", "第一期和第二期的地表有什么不一样？标明范围",
               "提取随时间改变的部分", "请分析时序影像并标识发生改变的位置", "请圈出今昔不同的地方",
               "帮我检查这对影像中的真实变化", "上次到这次，哪些地方发生了地物变更？"],
    "detect": ["用框圈住每辆汽车", "标出所有风电机组的矩形边界", "桥在哪？每座单独框起来",
               "给每处机场返回一个框", "帮我定位大坝，输出左上角和右下角坐标", "在井盖周围画小方框",
               "标记出每一个足球场的外包矩形", "把每处工厂都框起来", "请逐一圈选风机并输出检测框",
               "用方框找出这幅图里所有的车", "列出桥梁各自的包围框", "一个目标一个框，找出所有体育场"],
}


def rows():
    texts = {task: set() for task in TASKS}
    for row in read(POOL/"equal/instructions_train.jsonl"):
        task = row["task"]
        texts[task].add(row["instruction"])
        if task != "change":
            texts[task].update(t.format(row["query"]) for t in ALTERNATIVES[task])
    texts["change"].update(ALTERNATIVES["change"])
    train = [(t, q) for t in TASKS for q in sorted(texts[t])]
    held = [(t, q) for t in TASKS for q in HELD[t]]
    original = sorted({(r["task"], r["instruction"]) for phase in ("legacy", "pilot")
                       for r in read(EVAL[phase][0]/"instructions_val.jsonl")})
    alternate = sorted({(r["task"], rephrase(r)) for r in read(EVAL["pilot"][0]/"instructions_val.jsonl")})
    tests = dict(original=original, alternate=alternate, held=held)
    previous = {r["instruction"] for r in read(EVAL["legacy"][0]/"instructions_train.jsonl")}
    require(not ((previous | {q for _, q in train}) & {q for s in tests.values() for _, q in s}),
            "Prompt overlap")
    return train, tests


@torch.no_grad()
def embed(backbone, prompts):
    """Text precedes image tokens in this model. Cache the causal instruction prefix."""
    device = next(backbone.parameters()).device
    parts = []
    for start in range(0, len(prompts), 16):
        spans = [backbone.sequence(text, 1, 1, device) for text in prompts[start:start+16]]
        seq = [ids[0, :span.stop] for ids, span in spans]
        ids = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True)
        lengths = torch.tensor([len(x) for x in seq], device=device)
        mask = torch.arange(ids.shape[1], device=device)[None] < lengths[:, None]
        states = backbone.net.language_model(input_ids=ids, attention_mask=mask.long(),
                                             use_cache=False, return_dict=True).last_hidden_state
        parts.extend(states[i, span].float().mean(0) for i, (_, span) in enumerate(spans))
    return torch.stack(parts)


def fit(model, train):
    x = embed(model.backbone, [q for _, q in train])
    y = torch.tensor([TASKS.index(t) for t, _ in train], device=x.device)
    counts = y.bincount(minlength=len(TASKS))
    require(bool((counts > 0).all()), "Missing training task")
    model.requires_grad_(False)
    linear = model.router[-1].requires_grad_(True)
    optimizer = torch.optim.AdamW(linear.parameters(), lr=.001, weight_decay=.01)
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model.router(x), y, weight=counts.float().reciprocal())
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid routing loss")
        loss.backward()
        optimizer.step()
    return counts.tolist()


@torch.no_grad()
def probe(model, tests, inputs):
    result = {}
    for label, examples in tests.items():
        tally = {k: dict(n=0, correct=0) for k in TASKS}
        for task, prompt in examples:
            answer = model(prompt=prompt, **inputs[task])
            tally[task]["n"] += 1
            tally[task]["correct"] += int(answer["task"] == task)
        result[label] = tally
    return result


def half_update(model, trained):
    """Interpolate only the two fitted tensors. Never touch the visual weights."""
    for key, p in model.router[-1].named_parameters():
        with torch.no_grad():
            p.lerp_(trained["router.1."+key].to(p), .5)


def run(name, conservative=False):
    base = ROOT/name
    path = base/"final"
    dest = ROOT/(name+("-blend" if conservative else "-language"))
    require(not dest.exists(), "Separate output already exists")
    require(checksum(path/"rs.safetensors") == parse(base/"checked.json")["sha256"], "Unverified model")
    require(checksum(POOL/"equal/instructions_train.jsonl") == MANIFEST, "Training manifest changed")
    for phase in ("pilot", "legacy"):
        check_val(*EVAL[phase][:2])
    train, tests = rows()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(.53)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model, meta = open_checkpoint(path, device)
    data = Instructions(EVAL["pilot"][0], "val", meta["size"], native=True)
    inputs = {t: model_inputs(data[next(i for i, item in enumerate(data.items) if item[1] == t)], device)
              for t in TASKS}
    parent_hash = checksum(path/"rs.safetensors")
    if conservative:
        full = ROOT/(name+"-language")
        result = parse(full/"routing.json")
        require(result["parent_sha256"] == parent_hash and
                checksum(full/"final/rs.safetensors") == result["sha256"], "Routing experiment changed")
        half_update(model, load_file(str(full/"final/rs.safetensors")))
        result["interpolation"] = .5
    else:
        result = dict(before=probe(model, tests, inputs), parent_sha256=parent_hash)
        trained = [p for p in model.parameters() if p.requires_grad]
        result["training_counts"] = fit(model, train)
        for p in trained:
            p.requires_grad_(True)
    result["after"] = probe(model, tests, inputs)
    meta["routing_update"] = dict(parent=name, steps=80, lr=.001, interpolation=.5 if conservative else 1.)
    save(model, dest/"final", meta)
    a, b = [load_file(str(p/"rs.safetensors")) for p in (path, dest/"final")]
    require(a.keys() == b.keys() and {k for k in a if not torch.equal(a[k], b[k])} ==
            {"router.1.bias", "router.1.weight"}, "Unexpected weight changes")
    result["sha256"] = checksum(dest/"final/rs.safetensors")
    atomic(dest/"routing.json", json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=VARIANTS)
    cli.add_argument("--conservative", action="store_true")
    args = cli.parse_args()
    run(args.name, args.conservative)
