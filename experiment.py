import argparse
import json
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from segmentor import SegmentationHead, edge_band, resize
from voc_data import CACHE, ROOT, SIZE

CLASSES = "background aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
SEED = 42


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def arrays(split, variant, cache=CACHE):
    manifest = json.loads((cache / f"{split}.json").read_text())
    levels = np.load(cache / f"{split}_features.npy", mmap_mode="r")
    labels = np.load(cache / f"{split}_labels.npy", mmap_mode="r")
    assert len(manifest["ids"]) == len(labels) == len(levels)
    if variant == "base":
        levels = levels[:, -1:]
    return levels, labels


def training_batches(features, labels, indices, stream):
    """Read the same shuffled rows, using large file reads for caches exceeding RAM."""
    if not stream:
        for idx in indices:
            yield features[idx], labels[idx]
        return
    if not features.flags.c_contiguous:
        raise ValueError("Streaming requires full, contiguous four-layer feature rows.")
    with open(features.filename, "rb", buffering=0) as xf, open(labels.filename, "rb", buffering=0) as yf:
        def fetch(idx):
            arrays = []
            for source, layout in ((xf, features), (yf, labels)):
                batch = np.empty((len(idx), *layout.shape[1:]), dtype=layout.dtype)
                for j, row in enumerate(idx):
                    source.seek(layout.offset + int(row)*layout.strides[0])
                    if source.readinto(batch[j]) != batch[j].nbytes:
                        raise IOError("Incomplete feature-cache row")
                arrays.append(batch)
            return arrays
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(fetch, indices[0])
            for idx in indices[1:]:
                ready = pending.result()
                pending = pool.submit(fetch, idx)
                yield ready
            yield pending.result()


def histogram(target, pred):
    valid = target != 255
    keys = target[valid].astype(np.int32) * 21 + pred[valid]
    return np.bincount(keys.ravel(), minlength=441).reshape(21, 21)


def summarize(cm):
    diag = cm.diagonal()
    iou = 100 * diag / (cm.sum(0) + cm.sum(1) - diag)
    return dict(mIoU=iou.mean(), pAcc=100 * diag.sum() / cm.sum(),
                mAcc=(100 * diag / cm.sum(1)).mean(), IoU=dict(zip(CLASSES, iou)),
                confusion=cm.tolist())


def training_loss(logits, edge, y):
    target = y[:, 1::2, 1::2].long()
    loss = F.cross_entropy(resize(logits, target.shape[-2:]), target, ignore_index=255)
    if edge is not None:
        edge_y = y[:, 2::4, 2::4]
        valid = edge_y != 255
        band = edge_band(edge_y, 2).float()
        pos_weight = ((valid.sum() - band.sum()) / band.sum().clamp_min(1)).clamp(1, 20)
        bce = F.binary_cross_entropy_with_logits(edge, band, pos_weight=pos_weight, reduction="none")
        loss = loss + .15 * (bce * valid).sum() / valid.sum().clamp_min(1)
    return loss


def foreground_dice(logits, y):
    # Equal weight per present foreground class; skip void pixels and absent classes.
    target = y[:, 2::4, 2::4].long()
    prob = resize(logits.float(), target.shape[-2:]).softmax(1)
    valid = (target != 255)[:, None]
    one_hot = F.one_hot(target.clamp(max=20), 21).permute(0, 3, 1, 2)
    truth = (one_hot * valid)[:, 1:]
    pred = (prob * valid)[:, 1:]
    area = truth.sum((0, 2, 3))
    hit = (pred * truth).sum((0, 2, 3))
    present = area > 0
    score = (2*hit + 1) / (area + pred.sum((0, 2, 3)) + 1)
    return ((1-score)*present).sum() / present.sum().clamp_min(1)


@torch.inference_mode()
def validate(model, variant, batch, cache=CACHE):
    features, labels = arrays("val", variant, cache)
    model.eval()
    cm = np.zeros((21, 21), np.int64)
    boundary_cm = np.zeros_like(cm)
    for i in range(0, len(labels), batch):
        x = torch.from_numpy(features[i:i+batch].copy()).cuda()
        target = labels[i:i+batch]
        with torch.autocast("cuda"):
            logits, _ = model(x)
        pred = resize(logits.float(), (SIZE, SIZE)).argmax(1).byte().cpu().numpy()
        band = edge_band(torch.from_numpy(target.copy()).cuda(), 8).cpu().numpy()
        cm += histogram(target, pred)
        boundary_cm += histogram(target[band], pred[band])
    scores = summarize(cm)
    scores.update(boundary_band_mIoU=summarize(boundary_cm)["mIoU"], images=len(labels),
                  boundary_confusion=boundary_cm.tolist(), grid="512x512", tta=False)
    return scores


def train(args):
    variant, batch = args.variant, args.batch
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model = SegmentationHead("boundary" if variant == "dice" else variant).to(device="cuda", memory_format=torch.channels_last)
    out = args.output_root / variant
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "head.pt"
    if args.evaluate:
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
    else:
        features, labels = arrays("train", variant, args.cache)
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4, fused=True)
        scaler = torch.amp.GradScaler("cuda")
        batches = math.ceil(len(labels) / batch)
        history = []
        order_rng = torch.Generator().manual_seed(SEED)
        aug_rng = np.random.default_rng(SEED)
        resume_path = out / "last_epoch.pt"
        signature = dict(variant=variant, batch=batch, epochs=args.epochs,
                         manifest=(args.cache/"train.json").read_text(), seed=SEED)
        if args.resume and resume_path.is_file():
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
            if state["signature"] != signature:
                raise ValueError("Resume checkpoint does not match the dataset or training configuration.")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            order_rng.set_state(state["order_rng"])
            aug_rng.bit_generator.state = state["aug_rng"]
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            history = state["history"]
        for epoch in range(len(history), args.epochs):
            start = time.monotonic()
            model.train()
            order = torch.randperm(len(labels), generator=order_rng).numpy()
            total_loss = torch.zeros((), device="cuda")
            chunks = np.array_split(order, batches)
            for j, (raw_x, raw_y) in enumerate(training_batches(features, labels, chunks, args.stream_cache)):
                x = torch.from_numpy(raw_x).cuda()
                y = torch.from_numpy(raw_y).cuda()
                if aug_rng.random() < .5:
                    x, y = x.flip([-1]), y.flip([-1])
                step = epoch * batches + j + 1
                lr = 3e-4 * min(1., step / 50) * (.05 + .95 * (1-step/(args.epochs*batches))**.9)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    logits, edge = model(x)
                    loss = training_loss(logits, edge, y)
                    if variant == "dice":
                        loss = loss + .3 * foreground_dice(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total_loss += loss.detach()
            row = dict(epoch=epoch+1, loss=total_loss.item()/batches, seconds=time.monotonic()-start)
            history.append(row)
            print(variant, row, flush=True)
            write_json(out / "history.json", history)
            if epoch + 1 in args.snapshot_epochs:
                snapshot = out / f"check_epoch_{epoch+1}.pt"
                tmp = snapshot.with_suffix(".tmp")
                torch.save(model.state_dict(), tmp)
                tmp.replace(snapshot)
            if args.resume:
                tmp = resume_path.with_suffix(".tmp")
                torch.save(dict(signature=signature, model=model.state_dict(), optimizer=opt.state_dict(),
                           scaler=scaler.state_dict(), history=history, order_rng=order_rng.get_state(),
                           aug_rng=aug_rng.bit_generator.state, cpu_rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state()),tmp)
                tmp.replace(resume_path)
        temp = out / "head.tmp"
        torch.save(model.state_dict(), temp)
        temp.replace(checkpoint)
        write_json(out / "config.json", dict(variant=variant, epochs=args.epochs, batch=batch, seed=SEED,
                   train_images=len(labels), params=sum(p.numel() for p in model.parameters()),
                   steps=args.epochs*batches, train_seconds=sum(row["seconds"] for row in history),
                   peak_training_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                   peak_training_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                   torch=torch.__version__, gpu=torch.cuda.get_device_name()))
    scores = validate(model, variant, batch, args.val_cache)
    write_json(out / "val512.json", scores)
    print(variant, {k:v for k,v in scores.items() if k in ("mIoU","pAcc","mAcc","boundary_band_mIoU")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=["base", "fusion", "boundary", "dice"])
    parser.add_argument("--epochs", default=16, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--cache", type=Path, default=CACHE, help="training feature cache")
    parser.add_argument("--val-cache", type=Path, default=CACHE)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--resume", action="store_true", help="save and resume completed training epochs")
    parser.add_argument("--stream-cache", action="store_true", help="prefetch full four-layer feature rows using large buffered OS reads")
    parser.add_argument("--snapshot-epochs", type=int, nargs="+", default=[], help="save additional heads for learning-curve diagnostics")
    train(parser.parse_args())
