"""Generate all README figures from the committed results (no training needed).

Run from the repository root after `pip install -r requirements.txt matplotlib`:

    python make_figures.py

Outputs are written to `figures/` and read from `results/`, `results_trainaug/`
and the demo source images in `figures/`. Figures use an English, Times New Roman
serif style and keep text to a minimum.
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
RESULTS = ROOT / "results"
TRAINAUG = ROOT / "results_trainaug"

FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_history(path):
    rows = read_json(path)
    return [r["epoch"] for r in rows], [r["loss"] for r in rows]


def demo_figure():
    """Two source images side by side, no captions or titles."""
    overlay = Image.open(FIG / "demo_overlay.png").convert("RGB")
    mask = Image.open(FIG / "demo_mask.png").convert("RGB")
    w, h = overlay.size
    gap = 10
    canvas = Image.new("RGB", (2 * w + gap, h), "white")
    canvas.paste(overlay, (0, 0))
    canvas.paste(mask, (w + gap, 0))
    canvas.save(FIG / "demo.png")


def loss_figure():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (title, folder) in zip(axes, [("VOC", RESULTS), ("trainaug", TRAINAUG)]):
        for name, ls, marker in (("base", "-", "o"), ("dice", "--", "s")):
            epochs, loss = load_history(folder / name / "history.json")
            ax.plot(epochs, loss, ls, marker=marker, markersize=3, label=name)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(2, 17, 2))
        ax.legend(frameon=False)
    axes[0].set_ylabel("Loss")
    fig.tight_layout()
    fig.savefig(FIG / "loss_curves.png", bbox_inches="tight")
    plt.close(fig)


def convergence_figure():
    hist_epochs, hist_loss = load_history(TRAINAUG / "dice" / "history.json")
    ck = read_json(TRAINAUG / "convergence.json")["checkpoints"]
    ck = sorted(ck, key=lambda r: r["epoch"])

    fig, ax1 = plt.subplots(figsize=(6.2, 3.2))
    ax1.plot(hist_epochs, hist_loss, "o-", color="#1f4e79", markersize=3, label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")

    ax2 = ax1.twinx()
    ax2.plot([r["epoch"] for r in ck], [r["mIoU"] for r in ck], "s--",
             color="#c00000", markersize=4, label="Val mIoU")
    ax2.set_ylabel("Val mIoU (%)", color="#c00000")
    ax2.tick_params(axis="y", labelcolor="#c00000")
    ax2.set_ylim(82.8, 84.2)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "convergence.png", bbox_inches="tight")
    plt.close(fig)


def per_class_figure():
    rows = list(csv.DictReader((TRAINAUG / "per_class.csv").open(encoding="utf-8-sig")))
    base = {r["class"]: float(r["IoU"]) for r in rows if r["model"] == "base" and r["protocol"] == "square_single"}
    dice = {r["class"]: float(r["IoU"]) for r in rows if r["model"] == "dice" and r["protocol"] == "square_single"}
    names = list(base)
    delta = np.array([dice[c] - base[c] for c in names])
    order = np.argsort(delta)
    names = [names[i] for i in order]
    delta = delta[order]
    colors = ["#2e7d32" if d >= 0 else "#c62828" for d in delta]

    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    ax.barh(range(len(names)), delta, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Δ IoU (dice − base)")
    fig.tight_layout()
    fig.savefig(FIG / "per_class_delta.png", bbox_inches="tight")
    plt.close(fig)


def model_comparison_figure():
    rows = list(csv.DictReader((TRAINAUG / "metrics.csv").open(encoding="utf-8-sig")))
    models = ["base", "dice", "dice_guided", "dual", "dual_guided"]
    labels = ["base", "dice", "dice+RGB", "dual", "dual+RGB"]
    protos = ["square_single", "square_msflip", "center_single", "center_msflip"]
    proto_labels = ["full single", "full 10-view", "center single", "center 10-view"]
    data = {p: [float(next(r["mIoU"] for r in rows if r["model"] == m and r["protocol"] == p)) for m in models]
            for p in protos}

    x = np.arange(len(models))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, (p, pl) in enumerate(zip(protos, proto_labels)):
        ax.bar(x + (i - 1.5) * width, data[p], width, label=pl)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mIoU (%)")
    ax.set_ylim(82.5, 84.6)
    ax.legend(fontsize=8, ncol=4, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    demo_figure()
    loss_figure()
    convergence_figure()
    per_class_figure()
    model_comparison_figure()
    print("wrote figures to", FIG)
