"""Export the per-class comparison, paired bootstrap intervals and prediction examples."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
from importlib.metadata import version

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from experiment import CLASSES, write_json
from predict import Predictor
from voc_data import DATA, ROOT, SHA, records

NAMES = ("base", "fusion", "boundary", "augmented", "adapted", "guided", "boundary_guided", "context", "context_guided",
         "dice", "dice_guided", "dual", "dual_guided", "lora")
PAIRS = (("boundary_guided","base"), ("context_guided","base"), ("fusion","base"), ("boundary","fusion"), ("augmented","boundary"),
         ("adapted","augmented"), ("guided","adapted"), ("boundary_guided","boundary"), ("context","boundary"),
         ("context_guided","context"), ("context_guided","boundary_guided"), ("dice","boundary"),
         ("dice_guided","dice"), ("dice_guided","base"), ("dice_guided","boundary_guided"),
         ("dual","base"), ("dual_guided","dual"), ("dual_guided","base"),
         ("lora","augmented"), ("lora","adapted"), ("lora","base"))
RUNS = ROOT / "runs"


def comparisons():
    protocols = ("square_single", "center_single", "center_msflip")
    intervals = {}
    with (RUNS / "per_class.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["protocol", "class", *NAMES, "dice_guided_minus_base_pp"])
        for grid in (*protocols, "native_single", "square_msflip", "native_msflip"):
            scores = {}
            for name in NAMES:
                path = RUNS / name / f"{grid}.json"
                if path.exists():
                    scores[name] = json.loads(path.read_text())["IoU"]
            for cls in CLASSES:
                values = [round(scores[name][cls], 4) if name in scores else "" for name in NAMES]
                writer.writerow([grid, cls, *values, round(scores["dice_guided"][cls]-scores["base"][cls], 4)])
    for grid in (*protocols, "square_msflip"):
        names = [n for n in NAMES if (RUNS / n / f"{grid}_counts.npy").exists()]
        pairs = [(a,b) for a,b in PAIRS if a in names and b in names]
        counts = [np.load(RUNS / name / f"{grid}_counts.npy") for name in names]
        rng = np.random.default_rng(42)
        deltas = []
        for _ in range(2000):
            idx = rng.integers(0, len(counts[0]), len(counts[0]))
            scores = []
            for counts_model in counts:
                hit, pred, gt = counts_model[idx].sum(0)
                scores.append(100 * np.mean(hit / (pred+gt-hit)))
            by_name = dict(zip(names, scores))
            deltas.append([by_name[a]-by_name[b] for a,b in pairs])
        intervals[grid] = dict(zip([f"{a}-{b}" for a,b in pairs],
                               np.percentile(deltas, [2.5, 97.5], axis=0).T.tolist()))
    write_json(RUNS / "paired_ci95.json", intervals)


def examples():
    rows = records(DATA, "val")
    sample = [rows[i] for i in np.linspace(0, len(rows)-1, 6).astype(int)]
    canvas = Image.new("RGB", (4*245, 42+6*182), "#f4f4f2")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for j, label in enumerate(["Input", "VOC ground truth", "DINOv3 + PSPNet", "Fusion + edge + Dice + RGB"]):
        draw.text((j*245+8, 12), label, fill="#222222", font=font)
    base, adapted = Predictor("base"), Predictor("dice_guided")
    for i, (name, img, seg) in enumerate(sample):
        with Image.open(img) as im, Image.open(seg) as target:
            panels = [im.convert("RGB"), target.convert("RGB"), base(im).convert("RGB"), adapted(im).convert("RGB")]
        for j, panel in enumerate(panels):
            panel.thumbnail((235, 154), Image.Resampling.BILINEAR if j == 0 else Image.Resampling.NEAREST)
            canvas.paste(panel, (j*245+(245-panel.width)//2, 42+i*182+(154-panel.height)//2))
        draw.text((8, 42+i*182+155), name, fill="#333333", font=font)
    canvas.save(RUNS / "examples.jpg", quality=92)


def export_results():
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    metrics = []
    for name in (*NAMES, "deeplab"):
        for path in sorted((RUNS / name).glob("*.json")):
            dst = folder / name
            dst.mkdir(exist_ok=True)
            shutil.copyfile(path, dst / path.name)
            row = json.loads(path.read_text())
            if "mIoU" in row and path.stem != "val512":
                metrics.append([name, path.stem, row["images"], *[row.get(key,"") for key in
                                ("mIoU","pAcc","mAcc","boundary_band_mIoU")]])
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["model","protocol","images","mIoU_percent","pAcc_percent","mAcc_percent","boundary_band_mIoU_percent"])
        writer.writerows(metrics)
    for name in ("paired_ci95.json","per_class.csv","examples.jpg","dataset_audit.json"):
        if (RUNS / name).is_file():
            shutil.copyfile(RUNS / name, folder / name)
    if (RUNS / "presence/config.json").is_file():
        shutil.copyfile(RUNS / "presence/config.json", folder / "presence_config.json")
    checkpoints = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for name in (*NAMES, "presence") for p in sorted((RUNS/name).glob("*.pt"))}
    write_json(folder / "environment.json", dict(python=platform.python_version(), platform=platform.system(),
               packages={name:version(name) for name in ("torch","torchvision","numpy","Pillow")},
               gpu=torch.cuda.get_device_name(), cuda_runtime=torch.version.cuda,
               backbone_sha256=SHA, checkpoint_sha256=checkpoints))
    repeat = RUNS / "reproduction/base/val512.json"
    if repeat.is_file():
        shutil.copyfile(repeat, folder / "base/independent_environment_val512.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples-only", action="store_true")
    args = parser.parse_args()
    if not args.examples_only:
        comparisons()
    examples()
    if not args.examples_only:
        export_results()
