"""Evaluate one checkpoint on full VOC images without reusing training caches."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from step.data import Normalize, split_rows, val_batches
from step.inference import forward_full, load_model, predict, to_mask
from step.io import digest, write_json
from step.metrics import confusion, summarize
from step.models.segmentor import edge_band, resize
from step.paths import DATA


class Counts:
    def __init__(self):
        self.cm = []
        self.edges = []
        self.native = np.zeros((21, 21), np.int64)

    def accumulate(self, y, pred, band):
        self.cm.append(confusion(y, pred))
        self.edges.append(confusion(y[band], pred[band]))

    def finish(self, directory, label, details, native):
        grid = np.stack(self.cm)
        boundary = np.stack(self.edges)
        scores = summarize(grid.sum(0))
        scores.update(
            details,
            images=len(grid),
            valid_pixels=int(grid.sum()),
            boundary_band_mIoU=summarize(boundary.sum(0))["mIoU"],
            boundary_pixels=int(boundary.sum()),
        )
        if native:
            scores["native"] = summarize(self.native)
        write_json(directory / f"{label}.json", scores)
        np.savez_compressed(
            directory / f"{label}_counts.npz", grid=grid.astype(np.int32), edge=boundary.astype(np.int32)
        )
        return scores


@torch.inference_mode()
def evaluate(args, model, cfg, epoch, recorded):
    if cfg.get("smoke"):
        raise ValueError("Smoke weights cannot be used for benchmark reporting")
    val = split_rows(args.data, "val")
    directory = args.output or args.checkpoint.parent / f"eval_{args.checkpoint.stem}"
    directory.mkdir(parents=True, exist_ok=True)
    batch_size = args.batch or cfg["val_batch"]
    norm = Normalize()
    meter = Counts()
    native = not args.grid_only
    # The band contains both valid endpoints of horizontal or vertical label changes.
    info = dict(
        epoch=epoch,
        checkpoint_sha256=digest(args.checkpoint),
        size=model.size,
        grid="full_square",
        tta=False,
        heads=1,
        views=1,
        batch_size=batch_size,
        edge_distance=8,
        split="val",
        train=cfg["train"],
        variant=cfg["arch"],
        depth=cfg["depth"],
        uncached=True,
        seed=cfg["seed"],
        image_resize="PIL bilinear",
        mask_resize="PIL nearest",
    )
    start = time.perf_counter()
    with ThreadPoolExecutor(6) as pool:
        for j, (rgb, labels) in enumerate(val_batches(pool, val, model.size, batch_size)):
            start_row = j * batch_size
            batch = val[start_row : start_row + len(rgb)]
            x = norm(rgb)
            logits = forward_full(model, x)
            if j == 0:
                with torch.autocast("cuda"):
                    direct = model(x)[0]
                torch.testing.assert_close(
                    logits, resize(direct.float(), logits.shape[-2:]), atol=0.02, rtol=0.001
                )
            bands = edge_band(labels.cuda(), 8).cpu().numpy()
            truth = labels.numpy()
            original = []
            if native or args.save_masks:
                for row in batch:
                    with Image.open(row[2]) as mask:
                        original.append(np.array(mask))
            pred = logits.argmax(1).byte().cpu().numpy()
            for i, (name, _, _) in enumerate(batch):
                meter.accumulate(truth[i], pred[i], bands[i])
                if original:
                    ids = resize(logits[i : i + 1], original[i].shape).argmax(1)[0].byte().cpu().numpy()
                    meter.native += confusion(original[i], ids)
                    if args.save_masks:
                        path = directory / "masks_raw"
                        path.mkdir(exist_ok=True)
                        to_mask(ids).save(path / f"{name}.png")
            if j % 40 == 0:
                print(f"{start_row + len(rgb)}/{len(val)} {time.perf_counter() - start:.1f}s", flush=True)
    result = meter.finish(directory, "raw", dict(**info, rgb_guided=False), native)
    print("mIoU", result["mIoU"], "boundary band", result["boundary_band_mIoU"])
    if result["valid_pixels"] != recorded["valid_pixels"]:
        raise ValueError("Validation pixel count mismatch")
    if abs(result["mIoU"] - recorded["mIoU"]) > 0.01:
        raise ValueError(f"mIoU mismatch vs training-time validation: {recorded['mIoU']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--image", type=Path, help="Predict this image instead of evaluating the validation set")
    p.add_argument("--output", type=Path, help="Evaluation folder, or indexed mask PNG for --image")
    p.add_argument("--batch", type=int)
    p.add_argument("--grid-only", action="store_true")
    p.add_argument("--save-masks", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    model, cfg, epoch, metrics = load_model(args.checkpoint)
    if args.image:
        if (
            not args.output
            or args.output.suffix.lower() != ".png"
            or args.output.resolve() == args.image.resolve()
        ):
            p.error("Choose a separate .png for --output with --image")
        with Image.open(args.image) as image:
            mask = predict(model, image)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        mask.save(args.output)
        print(f"{mask.size} {args.output}")
    else:
        evaluate(args, model, cfg, epoch, metrics)
