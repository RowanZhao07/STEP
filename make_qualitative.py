"""Regenerate the qualitative comparison grid: input / GT / base / ours.

The trained heads live outside the repository (git-ignored), so point `--run-root`
at the directory that holds `base/head.pt` and `dice/head.pt` (default: runs/).

    python make_qualitative.py --run-root <dir> --out figures/examples.jpg
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from voc_data import DATA, ROOT, records
from predict import Predictor, palette

plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "figures" / "examples.jpg")
    p.add_argument("--n", type=int, default=6)
    args = p.parse_args()

    rows = records(DATA, "val")
    step = len(rows) // args.n
    picks = [rows[i * step] for i in range(args.n)]

    pal = palette()
    base = Predictor("base", args.run_root)
    ours = Predictor("dice_guided", args.run_root)

    panels = []
    for image_id, image_path, mask_path in picks:
        with Image.open(image_path) as im:
            img = im.convert("RGB")
        with Image.open(mask_path) as seg:
            gt = seg.convert("P")
        gt.putpalette(pal)
        panels.append((img, gt, base(img), ours(img)))

    fig, axes = plt.subplots(args.n, 4, figsize=(7.0, 1.85 * args.n))
    for c, h in enumerate(["Input", "GT", "Base", "Ours"]):
        axes[0, c].set_title(h)
    for r in range(args.n):
        for c, im in enumerate(panels[r]):
            axes[r, c].imshow(im)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            axes[r, c].set_frame_on(False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
