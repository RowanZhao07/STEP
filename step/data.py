"""Paired VOC transforms, deterministic sample seeds and a full-resolution evaluation grid."""

import hashlib
import json
import random

import numpy as np
import torch
from PIL import Image

from step.paths import RESULTS
from step.voc import records


def split_rows(root, split):
    """Check the ordered IDs used to index the per-image validation counts."""
    rows = records(root, split)
    signature = hashlib.sha256("\n".join(r[0] for r in rows).encode()).hexdigest()
    expected = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))[split]
    if expected["ids_sha256"] != signature or expected["images"] != len(rows):
        raise ValueError("Official VOC2012 segmentation split required")
    return rows


def load_pair(row):
    with Image.open(row[1]) as photo, Image.open(row[2]) as mask:
        x, y = photo.convert("RGB"), mask.copy()
    if y.mode not in ("P", "L") or x.size != y.size:
        raise ValueError(row[0])
    a = np.asarray(y)
    if not ((a <= 20) | (a == 255)).all():
        raise ValueError(row[0])
    return x, y


def transform(pair, side, mode="val", seed=None):
    x, y = pair
    rng = random.Random(seed) if mode != "val" else None
    w, h = x.size
    if mode == "voc":
        # Clamp each scaled dimension to the crop size before drawing the crop.
        scale = rng.uniform(0.5, 2.0)
        w, h = max(side, round(w * scale)), max(side, round(h * scale))
    elif mode == "val":
        w = h = side
    else:
        raise ValueError(mode)
    x = x.resize((w, h), Image.Resampling.BILINEAR)
    y = y.resize((w, h), Image.Resampling.NEAREST)
    if rng is not None:
        top, left = rng.randint(0, h - side), rng.randint(0, w - side)
        if h != side or w != side:
            box = left, top, left + side, top + side
            x, y = x.crop(box), y.crop(box)
        if rng.random() < 0.5:
            x, y = (
                x.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                y.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
            )
    return np.asarray(x), np.asarray(y)


def batches(pool, items, batch_size, map_one):
    """Prefetch only two batches. No worker-side RNG state or CUDA calls."""

    def request(offset):
        return [pool.submit(map_one, item) for item in items[offset : offset + batch_size]]

    jobs = request(0)
    for i in range(0, len(items), batch_size):
        current, jobs = jobs, request(i + batch_size)
        pairs = [j.result() for j in current]
        yield tuple(torch.from_numpy(np.stack(group)) for group in zip(*pairs))


def training_batches(pool, pairs, cfg, epoch):
    rng = np.random.default_rng([cfg.seed, epoch])
    order = rng.permutation(len(pairs))
    seeds = rng.integers(0, 2**32, size=len(order))

    def get(t):
        i, seed = t
        return transform(pairs[i], cfg.size, cfg.aug, int(seed))

    yield from batches(pool, list(zip(order, seeds)), cfg.batch, get)


def val_batches(pool, rows, side, batch_size):
    def get(row):
        return transform(load_pair(row), side)

    yield from batches(pool, rows, batch_size, get)


class Normalize:
    def __init__(self):
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")

    def __call__(self, images):
        x = images.cuda(non_blocking=True).float().div_(255)
        return x.sub_(self.mean).div_(self.std).permute(0, 3, 1, 2)
