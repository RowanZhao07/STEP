"""Fine-tune a VOC model and select the best single-view validation mIoU."""

import argparse
import ctypes
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from step.data import Normalize, load_pair, split_rows, training_batches, val_batches
from step.io import digest, write_json
from step.metrics import confusion, summarize
from step.models.model import StepModel, criterion
from step.models.segmentor import resize
from step.paths import DATA, ROOT, RUNS
from step.presets import MODELS
from step.voc import SHA


def atomic_save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


class Validation:
    """Reuse the frozen prefix across epochs and run all trainable blocks each time."""

    def __init__(self, rows, cfg, pool, norm):
        self.rows = rows
        self.pool = pool
        self.norm = norm
        self.size = cfg.size
        self.batch = cfg.val_batch
        self.cache = None if cfg.no_cache else []

    @torch.inference_mode()
    def evaluate(self, model):
        model.eval()
        cm = np.zeros((21, 21), np.int64)
        cache_hit = bool(self.cache)
        data = self.cache if cache_hit else val_batches(self.pool, self.rows, self.size, self.batch)
        for batch in data:
            if cache_hit:
                frozen, rgb, y = batch
                frozen = tuple(a.cuda(non_blocking=True) for a in frozen)
                x = self.norm(rgb) if rgb is not None else None
            else:
                rgb, y = batch
                x = self.norm(rgb)
            with torch.autocast("cuda", dtype=torch.float16):
                if not cache_hit:
                    frozen = model.prefix(x)
                    if self.cache is not None:
                        keep_rgb = model.arch != "base"
                        self.cache.append((tuple(a.cpu() for a in frozen), rgb if keep_rgb else None, y))
                logits, _ = model.finish(frozen, x)
            pred = resize(logits.float(), (self.size, self.size)).argmax(1).byte().cpu().numpy()
            cm += confusion(y.numpy(), pred)
        if np.any(cm.sum(1) == 0):
            if len(self.rows) >= 1449:
                raise RuntimeError("Missing VOC validation class")
            # Smoke tests may not include every class. Never report them as benchmarks.
            union = cm.sum(0) + cm.sum(1) - cm.diagonal()
            scores = dict(
                mIoU=float((100 * cm.diagonal()[union > 0] / union[union > 0]).mean()),
                pAcc=float(100 * cm.trace() / cm.sum()),
                mAcc=0.0,
                partial=True,
            )
        else:
            scores = summarize(cm)
        return dict(
            mIoU=float(scores["mIoU"]),
            pAcc=float(scores["pAcc"]),
            mAcc=float(scores["mAcc"]),
            valid_pixels=int(cm.sum()),
        ), scores


def configure(cfg, model):
    groups = [dict(params=list(model.head.parameters()), peak=cfg.lr, lr=cfg.lr)]
    for i in range(model.start, 12):
        peak = cfg.bb_lr * cfg.decay ** (11 - i)
        groups.append(dict(params=list(model.vit.blocks[i].parameters()), peak=peak, lr=peak))
    if cfg.depth:
        groups.append(dict(params=list(model.vit.norm.parameters()), peak=cfg.bb_lr, lr=cfg.bb_lr))
    params = [p for g in groups for p in g["params"]]
    assert len(set(params)) == len(params) and set(params) == {
        p for p in model.parameters() if p.requires_grad
    }
    return torch.optim.AdamW(groups, weight_decay=cfg.wd, fused=True), params


def rate(progress, cfg):
    if progress < cfg.warmup:
        return 0.05 + 0.95 * progress / cfg.warmup
    t = (progress - cfg.warmup) / (cfg.epochs - cfg.warmup)
    return 0.01 + 0.99 * (0.5 + 0.5 * math.cos(math.pi * t))


def one_epoch(model, opt, params, scaler, pool, pairs, cfg, epoch, norm):
    model.train()
    loss_sum = torch.zeros((), device="cuda")
    norm_sum = torch.zeros_like(loss_sum)
    steps = math.ceil(len(pairs) / cfg.batch)
    t0 = time.perf_counter()
    for j, (rgb, y) in enumerate(training_batches(pool, pairs, cfg, epoch)):
        x = norm(rgb)
        y = y.cuda(non_blocking=True)
        mult = rate(epoch - 1 + (j + 1) / steps, cfg)
        for group in opt.param_groups:
            group["lr"] = mult * group["peak"]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, edges = model(x)
            loss = criterion(logits, edges, y, cfg.dice, cfg.edge, cfg.stride)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_norm = nn.utils.clip_grad_norm_(params, cfg.clip)
        scaler.step(opt)
        scaler.update()
        norm_sum += grad_norm.detach().nan_to_num(posinf=0.0)
        loss_sum += loss.detach() * len(x)
        if epoch == 1 and j in (0, 19, 99):
            print(
                f"step {j + 1}/{steps} loss={loss.item():.4f} elapsed={time.perf_counter() - t0:.1f}s "
                f"peak={torch.cuda.max_memory_allocated() / 2**20:.0f} MiB",
                flush=True,
            )
    loss_value = loss_sum.item() / len(pairs)
    if not math.isfinite(loss_value):
        raise FloatingPointError(f"Loss {loss_value} at epoch {epoch}")
    return dict(
        loss=loss_value,
        grad_norm=norm_sum.item() / steps,
        scale=scaler.get_scale(),
        lr=opt.param_groups[0]["lr"],
        train_s=time.perf_counter() - t0,
        steps=steps,
    )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODELS)
    p.set_defaults(depth=4, size=640, aug="voc", decay=1.0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--val-batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--bb-lr", type=float, default=1.0e-5)
    p.add_argument("--wd", type=float, default=1.0e-4)
    p.add_argument("--warmup", type=float, default=1.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--stride", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--dice", type=float, default=0.2)
    p.add_argument("--edge", type=float, default=0.1)
    p.add_argument("--gate", choices=("shared", "none", "shift", "residual", "separate"),
                   default="shared", help="Which STEP-C corrections use the predicted edge map")
    p.add_argument("--save-epoch", type=int, help="Also keep a pre-specified epoch for matched comparisons")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--smoke", action="store_true", help="Limited images in a separate smoke directory")
    args = p.parse_args()
    if args.batch < 2 or 1464 % args.batch == 1 or args.epochs <= args.warmup:
        p.error("PSP pooling needs at least 2 images per training batch and epochs > warmup")
    args.arch = MODELS[args.name]
    if args.gate != "shared" and args.arch != "query":
        p.error("--gate ablations require query4")
    if args.save_epoch is not None and not 1 <= args.save_epoch <= args.epochs:
        p.error("--save-epoch must be within the training schedule")
    return args


def train(cfg):
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    run = cfg.name if cfg.gate == "shared" else f"{cfg.name}_{cfg.gate}"
    out = RUNS / ("smoke" if cfg.smoke else "experiments") / run
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "last.pt"
    if not cfg.resume and (out / "config.json").exists():
        raise FileExistsError(f"Use a new name or --resume for {out}")
    rows = split_rows(cfg.data, "train")
    val = split_rows(cfg.data, "val")
    if cfg.smoke:
        rows, val = rows[: cfg.batch * 5], val[: cfg.val_batch * 2]
    model = StepModel(cfg.arch, cfg.depth, cfg.size, cfg.gate)
    opt, params = configure(cfg, model)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096)
    norm = Normalize()
    history = []
    best = -1.0
    meta = {k: v for k, v in vars(cfg).items() if k not in ("resume", "data")}
    meta.update(
        backbone_sha256=SHA,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        train=len(rows),
        val=len(val),
        params=sum(p.numel() for p in params),
        head_params=sum(p.numel() for p in model.head.parameters()),
    )
    source_files = [
        "step/train.py",
        "step/models/model.py",
        "step/models/segmentor.py",
        "step/data.py",
        "step/voc.py",
        "step/metrics.py",
        "step/io.py",
        "step/paths.py",
        "step/presets.py",
    ]
    if cfg.arch != "base":
        source_files.append("step/models/query_head.py")
    sources = {name: digest(ROOT / name) for name in source_files}
    resuming = cfg.resume and checkpoint.exists()
    if resuming:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != meta:
            raise ValueError("Resume settings differ")
        model.restore(state["net"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        history, best = state["history"], state["best"]
        del state
    elif (out / "best.pt").exists() or (out / "history.json").exists():
        raise FileExistsError(f"Missing optimizer state. Choose a fresh STEP_RUNS_ROOT for {cfg.name}.")
    print(json.dumps(meta), flush=True)
    if len(history) == cfg.epochs:
        print("Already completed", cfg.name)
        return
    write_json(out / "config.json", meta)
    write_json(out / "sources.json", sources)
    with ThreadPoolExecutor(cfg.workers) as pool:
        pairs = list(pool.map(load_pair, rows))
        validation = Validation(val, cfg, pool, norm)
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(len(history) + 1, cfg.epochs + 1):
            record = one_epoch(model, opt, params, scaler, pool, pairs, cfg, epoch, norm)
            print(
                f"{cfg.name} epoch {epoch} train {record['train_s']:.1f}s loss {record['loss']:.5f}",
                flush=True,
            )
            start = time.perf_counter()
            metrics, scores = validation.evaluate(model)
            record.update(
                epoch=epoch,
                **metrics,
                val_s=time.perf_counter() - start,
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            )
            history.append(record)
            payload = dict(config=meta, epoch=epoch, net=model.export(), metrics=metrics)
            if epoch == cfg.save_epoch:
                atomic_save(payload, out / f"epoch{epoch}.pt")
            if metrics["mIoU"] > best:
                best = metrics["mIoU"]
                atomic_save(payload, out / "best.pt")
                write_json(out / "best.json", dict(epoch=epoch, **scores))
            atomic_save(
                dict(
                    **payload,
                    optimizer=opt.state_dict(),
                    scaler=scaler.state_dict(),
                    history=history,
                    best=best,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                checkpoint,
            )
            write_json(out / "history.json", history)
            print(
                f"{cfg.name} {epoch}/{cfg.epochs} val={metrics['mIoU']:.5f} best={best:.5f} "
                f"val_s={record['val_s']:.1f} peak={record['peak_MiB']:.0f}MiB",
                flush=True,
            )
            if (out / "pause").exists():
                print("Paused at epoch boundary", flush=True)
                return
    print("Complete", cfg.name, best, flush=True)


if __name__ == "__main__":
    train(options())
