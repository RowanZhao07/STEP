"""Paired second-stage runs starting from the same boundary-aware head."""
import argparse
import copy
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
from PIL import Image, ImageEnhance

from experiment import SEED, training_loss, write_json
from segmentor import SegmentationHead
from voc_data import DATA, ROOT, SIZE, LAYERS, encoder, input_tensor, records


class QVLowRank(nn.Module):
    """Independent rank-8 updates for Q and V of a fused Q/K/V projection."""
    def __init__(self, dim, rank=8, alpha=16):
        super().__init__()
        self.a = nn.Parameter(torch.randn(2, rank, dim) / dim**.5)
        self.b = nn.Parameter(torch.zeros(2, dim, rank))
        self.scale = alpha / rank

    def forward(self, weight):
        with torch.autocast("cuda", enabled=False):
            q, v = (self.b @ self.a * self.scale).unbind()
            return weight + torch.cat([q, torch.zeros_like(q), v])


def install_lora(blocks):
    adapters = nn.ModuleList()
    for block in blocks:
        proj = block.attn.qkv
        adapter = QVLowRank(proj.in_features).to(proj.weight.device)
        parametrize.register_parametrization(proj, "weight", adapter)
        adapters.append(adapter)
    return adapters


def apply_lora(model, run_root=ROOT / "runs"):
    blocks = model.blocks[-2:]
    adapters = install_lora(blocks)
    adapters.load_state_dict(torch.load(run_root / "lora/adapter.pt", weights_only=True))
    for block in blocks:
        parametrize.remove_parametrizations(block.attn.qkv, "weight", leave_parametrized=True)
    return model.requires_grad_(False).eval()


def augmented(row, seed):
    rng = np.random.default_rng(seed)
    with Image.open(row[1]) as source, Image.open(row[2]) as mask:
        image = source.convert("RGB")
        w, h = image.size
        if rng.random() < .65:
            size = min(w, h) * rng.uniform(.6, 1.)
            aspect = rng.uniform(.85, 1.15)
            cw, ch = min(w, round(size*aspect)), min(h, round(size/aspect))
            x, y = rng.integers(w-cw+1), rng.integers(h-ch+1)
            box = (x, y, x+cw, y+ch)
            image, mask = image.crop(box), mask.crop(box)
        image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        mask = mask.resize((SIZE, SIZE), Image.Resampling.NEAREST)
        image = ImageEnhance.Color(image).enhance(rng.uniform(.85, 1.15))
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(.85, 1.15))
        if rng.random() < .5:
            image, mask = (v.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for v in (image, mask))
        return np.array(image), np.array(mask)


class SharedEncoder:
    """Compute the frozen prefix once, then branch into original and adapted tails."""

    def __init__(self):
        self.model = encoder()
        self.tail = copy.deepcopy(self.model.blocks[-2:])

    def __call__(self, images, tuned=True):
        model = self.model
        tokens, (h, w) = model.prepare_tokens_with_masks(images)
        rope = model.rope_embed(H=h, W=w)

        def grid(x):
            x = model.norm(x)[:, 1 + model.n_storage_tokens:]
            return x.transpose(1, 2).reshape(len(images), 384, h, w).half()

        maps = []
        for i, block in enumerate(model.blocks[:10]):
            tokens = block(tokens, rope)
            if i in LAYERS:
                maps.append(grid(tokens))

        def finish(blocks):
            x = tokens
            for block in blocks:
                x = block(x, rope)
            return torch.stack([*maps, grid(x)], dim=1)

        return finish(model.blocks[-2:]), finish(self.tail) if tuned else None


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rng = np.random.default_rng(SEED)
    rows = records(args.data, "train")
    backbone = SharedEncoder()
    backbone.tail.requires_grad_(not args.lora)
    adapters = install_lora(backbone.tail) if args.lora else None
    names = ["lora"] if args.lora else ["augmented", "adapted"]
    heads, opts, history = {}, {}, {n: [] for n in names}
    for name in names:
        head = SegmentationHead("boundary").cuda().to(memory_format=torch.channels_last)
        head.load_state_dict(torch.load(ROOT / "runs/boundary/head.pt", weights_only=True))
        heads[name] = head
        groups = [dict(params=head.parameters(), lr=8e-5)]
        if name == "adapted":
            groups.append(dict(params=backbone.tail.parameters(), lr=8e-6))
        if name == "lora":
            groups.append(dict(params=adapters.parameters(), lr=8e-5))
        opts[name] = torch.optim.AdamW(groups, weight_decay=1e-4, fused=True)
    scalers = {n: torch.amp.GradScaler("cuda") for n in names}
    with ThreadPoolExecutor(8) as pool:
        for epoch in range(args.epochs):
            start = time.monotonic()
            order = rng.permutation(len(rows))
            total = {n: torch.zeros((), device="cuda") for n in names}
            for i in range(0, len(order), args.batch):
                idx = order[i:i+args.batch]
                images, masks = zip(*pool.map(augmented, (rows[j] for j in idx),
                                              rng.integers(0, 2**32, len(idx))))
                x, y = input_tensor(images), torch.from_numpy(np.stack(masks)).cuda()
                with torch.autocast("cuda"):
                    original, adapted = backbone(x)
                    if epoch == 0 and i == 0:
                        expected = torch.stack(backbone.model.get_intermediate_layers(x, n=LAYERS, reshape=True), 1)
                        torch.testing.assert_close(original, expected.half())
                        torch.testing.assert_close(original, adapted)
                for name in names:
                    levels = original if name == "augmented" else adapted
                    opt, scaler = opts[name], scalers[name]
                    progress = (epoch + i / len(order)) / args.epochs
                    for j, group in enumerate(opt.param_groups):
                        group["lr"] = (8e-6 if j == 1 and name == "adapted" else 8e-5) * (1-.9*progress)
                    opt.zero_grad(set_to_none=True)
                    torch.manual_seed(SEED + epoch * len(order) + i)
                    with torch.autocast("cuda"):
                        loss = training_loss(*heads[name](levels), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    total[name] += loss.detach() * len(idx)
            for name in names:
                folder = ROOT / "runs" / name
                folder.mkdir(exist_ok=True)
                row = dict(epoch=epoch+1, loss=total[name].item()/len(rows), paired_seconds=time.monotonic()-start)
                print(name, row, flush=True)
                history[name].append(row)
                write_json(folder / "history.json", history[name])
            # Last-epoch weights are selected before evaluation.
    for name in names:
        folder = ROOT / "runs" / name
        torch.save(heads[name].state_dict(), folder / "head.pt")
        params = sum(p.numel() for p in heads[name].parameters())
        if name == "adapted":
            torch.save(backbone.tail.state_dict(), folder / "tail.pt")
            params += sum(p.numel() for p in backbone.tail.parameters())
        config = dict(seed=SEED, epochs=args.epochs, batch=args.batch, init="boundary", head_lr=8e-5,
                      tail_lr=8e-6 if name=="adapted" else 0)
        if name == "lora":
            assert all(torch.count_nonzero(adapter.b).item() for adapter in adapters)
            torch.save(adapters.state_dict(), folder / "adapter.pt")
            count = sum(p.numel() for p in adapters.parameters())
            params += count
            config.update(rank=8, alpha=16, blocks=[10,11], target=["Q","V"], adapter_lr=8e-5, adapter_params=count)
        write_json(folder / "config.json", dict(**config, params=params))


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lora", action="store_true")
    run(parser.parse_args())
