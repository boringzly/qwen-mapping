"""Binary water / change baselines. Frozen Qwen3-VL visual tower, trainable pixel decoder."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel


def load_visual(directory):
    if directory is None:  # explicitly requested CPU smoke test
        config = Qwen3VLVisionConfig(depth=2, hidden_size=32, num_heads=4,
            intermediate_size=64, out_hidden_size=64, patch_size=16, spatial_merge_size=2,
            temporal_patch_size=2, num_position_embeddings=64, deepstack_visual_indexes=[])
    else:
        cfg = json.loads((directory / "config.json").read_text())
        if cfg["model_type"] != "qwen3_vl":
            raise ValueError("This loader supports dense Qwen3-VL checkpoints only")
        config = Qwen3VLVisionConfig(**cfg["vision_config"])
        pre = json.loads((directory / "preprocessor_config.json").read_text())
        if not (pre["image_mean"] == pre["image_std"] == [0.5] * 3):
            raise ValueError("Check model pixel normalization")
    config._attn_implementation = "sdpa"
    visual = Qwen3VLVisionModel(config)
    if directory:
        state = {}
        prefix = "model.visual."
        for file in sorted(directory.glob("*.safetensors")):
            with safe_open(str(file), framework="pt", device="cpu") as weights:
                for key in weights.keys():
                    if key.startswith(prefix):
                        state[key[len(prefix):]] = weights.get_tensor(key)
        visual.load_state_dict(state, strict=True)
    return visual.requires_grad_(False).eval()


def patchify(x, config):
    # Replicate a still frame along the time axis. Tokens are ordered by merge group.
    b, c, h, w = x.shape
    p, m, t = config.patch_size, config.spatial_merge_size, config.temporal_patch_size
    gh, gw = h // p, w // p
    if h % (p*m) or w % (p*m):
        raise ValueError(f"Resolution must be a multiple of {p*m}")
    x = x.reshape(b, c, gh//m, m, p, gw//m, m, p)
    x = x.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(-1, c, 1, p, p)
    return x.expand(-1, -1, t, -1, -1).reshape(b*gh*gw, -1)


def unmerge(tokens, b, h, w, m):
    return (tokens.reshape(b, h//m, w//m, m, m, -1)
            .permute(0, 5, 1, 3, 2, 4).reshape(b, -1, h, w))


@torch.no_grad()
def features(visual, images):
    b, times, c, h, w = images.shape
    cfg = visual.config
    x = images.reshape(b*times, c, h, w).to(dtype=visual.dtype)
    grid = torch.tensor([[1, h//cfg.patch_size, w//cfg.patch_size]] * (b*times), device=x.device)
    # Preserve the patch grid before the 2x2 language-model merger.
    maps = []
    def capture(module, inputs, outputs):
        maps.append(unmerge(outputs, b*times, h//cfg.patch_size, w//cfg.patch_size,
                            cfg.spatial_merge_size))
    handles = [visual.blocks[i].register_forward_hook(capture)
               for i in (len(visual.blocks)//2-1, len(visual.blocks)-1)]
    try:
        visual(patchify(x, cfg), grid_thw=grid)
    finally:
        for handle in handles:
            handle.remove()
    f = torch.cat(maps, 1).float()
    if times == 1:
        return f
    a, b2 = f[0::2], f[1::2]
    return torch.cat([(a-b2).abs(), (a+b2)*0.5], 1)


def decoder(channels):
    return nn.Sequential(
        nn.Conv2d(channels, 64, 1), nn.GroupNorm(8, 64), nn.GELU(),
        nn.Conv2d(64, 32*4, 3, padding=1), nn.PixelShuffle(2),
        nn.GroupNorm(8, 32), nn.GELU(),
        nn.Conv2d(32, 16*4, 3, padding=1), nn.PixelShuffle(2),
        nn.GroupNorm(4, 16), nn.GELU(), nn.Conv2d(16, 1, 1))


class Tiles(Dataset):
    def __init__(self, args, split):
        self.root, self.size = args.data, args.size
        self.soft = args.teacher if split == "train" else None
        path = self.root / f"{args.task}_{split}.jsonl"
        self.rows = [json.loads(r) for r in path.read_text(encoding="utf8").splitlines()]
        if not self.rows or any(r["split"] != split or r["task"] != args.task for r in self.rows):
            raise ValueError(f"Check {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        ims = []
        for path in row["images"]:
            with Image.open(self.root / path) as im:
                rgb = im.convert("RGB").resize((self.size, self.size), Image.Resampling.BICUBIC)
                ims.append(torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float()/127.5 - 1)
        with Image.open(self.root / row["mask"]) as im:
            y = torch.from_numpy(np.array(im) == row["foreground"]).float().unsqueeze(0)
        item = {"x": torch.stack(ims), "y": y, "id": row["id"]}
        if self.soft:
            prob = np.load(self.soft / (row["id"] + ".npy"), allow_pickle=False)
            if prob.shape != tuple(y.shape[1:]) or not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
                raise ValueError(f"Expected aligned foreground probabilities for {row['id']}")
            item["prob"] = torch.from_numpy(prob.astype("float32")).unsqueeze(0)
        return item


def predict(visual, head, batch, device):
    x = features(visual, batch["x"].to(device))
    y = batch["y"].to(device)
    return F.interpolate(head(x), y.shape[-2:], mode="bilinear", align_corners=False), y


def objective(logits, y, prob=None, weight=0.3, pos_weight=1.):
    p = logits.sigmoid()
    dice = 1 - ((2*(p*y).sum((2, 3))+1)/(p.sum((2, 3))+y.sum((2, 3))+1)).mean()
    loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=logits.new_tensor(pos_weight)) + dice
    if prob is not None:
        loss = loss + weight * F.binary_cross_entropy_with_logits(logits, prob)
    return loss


@torch.no_grad()
def evaluate(visual, head, data, device, output=None):
    head.eval()
    tp = fp = fn = 0
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for batch in data:
        z, y = predict(visual, head, batch, device)
        mask, y = z >= 0, y.bool()
        tp += (mask & y).sum().item()
        fp += (mask & ~y).sum().item()
        fn += (~mask & y).sum().item()
        if output:
            for k, arr in zip(batch["id"], mask[:, 0].cpu().numpy()):
                Image.fromarray(arr.astype("uint8") * 255).save(output / (k + ".png"))
    return dict(fg_iou=tp/max(tp+fp+fn, 1), fg_f1=2*tp/max(2*tp+fp+fn, 1), tp=tp, fp=fp, fn=fn)


def run(args):
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if args.smoke:
        torch.set_num_threads(2)
    gpu = torch.cuda.is_available() and not args.smoke
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if gpu else torch.device("cpu")
    if gpu:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if gpu else "gloo")
    torch.manual_seed(42)
    visual = load_visual(args.model)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if gpu else torch.float32
    visual.to(device=device, dtype=dtype)
    head = decoder(visual.config.hidden_size * (2 if args.task == "water" else 4)).to(device)
    sets = {s: Tiles(args, s) for s in ["train", "val", "test"]}
    seen = set()
    for subset in sets.values():
        groups = {r["group"] for r in subset.rows}
        if groups & seen:
            raise ValueError("Group leakage between splits")
        seen.update(groups)
    sampler = DistributedSampler(sets["train"]) if world > 1 else None
    train = DataLoader(sets["train"], args.batch, sampler=sampler, shuffle=sampler is None)
    val = DataLoader(sets["val"], args.batch)
    test = DataLoader(sets["test"], args.batch)
    train_head = nn.parallel.DistributedDataParallel(head, device_ids=[device.index] if gpu else None) if world > 1 else head
    opt = torch.optim.AdamW(train_head.parameters(), lr=args.lr)
    best = -1
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        cfg = {**vars(args), "device": str(device), "world_size": world}
        (args.out/"config.json").write_text(json.dumps(cfg, default=str, indent=2), encoding="utf8")
        print("SMOKE ONLY (random weights)" if args.smoke else "Frozen Qwen3-VL", args.task, flush=True)
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_head.train()
        losses = []
        for batch in train:
            opt.zero_grad(set_to_none=True)
            z, y = predict(visual, train_head, batch, device)
            prob = batch["prob"].to(device) if "prob" in batch else None
            loss = objective(z, y, prob, args.weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        if rank == 0:
            scores = evaluate(visual, head, val, device)
            print("epoch", epoch+1, "rank0_loss", sum(losses)/len(losses), "val", scores, flush=True)
            if scores["fg_iou"] > best:
                best = scores["fg_iou"]
                torch.save(head.state_dict(), args.out/"best.pt")
        if world > 1:
            dist.barrier()
    if rank == 0:
        head.load_state_dict(torch.load(args.out/"best.pt", map_location=device, weights_only=True))
        metrics = evaluate(visual, head, test, device, args.out/"predictions")
        metrics.update(smoke=args.smoke, grouping=json.loads((args.data/"summary.json").read_text(
            encoding="utf8"))[args.task]["grouping"])
        (args.out/"test.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print("test", metrics)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["water", "change"])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path, help="local dense Qwen3-VL folder")
    mode.add_argument("--smoke", action="store_true", help="tiny random visual tower on CPU")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/demo"))
    p.add_argument("--teacher", type=Path, help="optional train-only .npy foreground probabilities")
    p.add_argument("--weight", type=float, default=0.3)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--size", type=int)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.0005)
    args = p.parse_args()
    args.size = args.size or (128 if args.smoke else 512)
    if args.epochs < 1 or args.batch < 1 or args.size < 32 or args.weight < 0:
        p.error("Invalid training settings")
    run(args)
