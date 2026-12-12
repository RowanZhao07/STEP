"""Generate all README figures from the committed results (no training needed).

Run from the repository root after `pip install -r requirements.txt matplotlib`:

    python make_figures.py

Outputs are written to `figures/` and read from `results/`, `results_trainaug/`
and the demo source images in `figures/`.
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
    "figure.dpi": 130,
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

VOC_COLORS = ("#000000", "#5bb4ff", "#ffaf32", "#c684ff", "#2cd3b4", "#ff5770", "#d6d955",
              "#f68040", "#ed7dcc", "#81c655", "#8f91ff", "#28c2cd", "#ffac9f", "#ffb43f",
              "#b4e63a", "#31c4ff", "#59d86b", "#de91fa", "#d77954", "#b19bff", "#f3669d")


def read_json(path):
    return json.loads((path).read_text(encoding="utf8"))


def load_history(path):
    rows = read_json(path)
    return [r["epoch"] for r in rows], [r["loss"] for r in rows]


def demo_figure():
    overlay = Image.open(FIG / "demo_overlay.png").convert("RGB")
    mask = Image.open(FIG / "demo_mask.png").convert("RGB")
    w, h = overlay.size
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4 * h / w))
    for ax, im, title in ((axes[0], overlay, "Detection + segmentation (dice_guided)"),
                          (axes[1], mask, "VOC class mask")):
        ax.imshow(im)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("PASCAL VOC2012 val 2007_000799 — 单图 Demo", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "demo.png", bbox_inches="tight")
    plt.close(fig)


def loss_figure():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, (title, folder, models) in zip(
        axes,
        [("VOC train (1,464)", RESULTS, ("base", "dice")),
         ("VOC + SBD trainaug (10,582)", TRAINAUG, ("base", "dice"))],
    ):
        for name, label, ls, marker in (("base", "base (PSP)", "-", "o"),
                                         ("dice", "dice (StrataEdge-PSP)", "--", "s")):
            epochs, loss = load_history(folder / name / "history.json")
            ax.plot(epochs, loss, ls, marker=marker, markersize=3, label=label)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("epoch")
        ax.set_xticks(range(2, 17, 2))
        ax.legend(fontsize=9, frameon=False)
    axes[0].set_ylabel("training loss")
    fig.tight_layout()
    fig.savefig(FIG / "loss_curves.png", bbox_inches="tight")
    plt.close(fig)


def convergence_figure():
    hist_epochs, hist_loss = load_history(TRAINAUG / "dice" / "history.json")
    ck = read_json(TRAINAUG / "convergence.json")["checkpoints"]
    ck = sorted(ck, key=lambda r: r["epoch"])
    ep = [r["epoch"] for r in ck]
    miou = [r["mIoU"] for r in ck]

    fig, ax1 = plt.subplots(figsize=(6.5, 3.4))
    ax1.plot(hist_epochs, hist_loss, "o-", color="#1f77b4", markersize=3, label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    ax2.plot(ep, miou, "s--", color="#d62728", markersize=4, label="VOC val mIoU")
    ax2.set_ylabel("VOC val mIoU (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(82.8, 84.2)

    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9, frameon=False)
    ax1.set_title("trainaug dice 收敛诊断（训练损失单调下降，验证 mIoU 第 8 轮见顶）", fontsize=10)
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
    colors = ["#2ca02c" if d >= 0 else "#d62728" for d in delta]

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.barh(range(len(names)), delta, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Δ IoU (dice − base, pp)")
    ax.set_title("trainaug 单尺度逐类 IoU 变化（绿=提升，红=下降）", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "per_class_delta.png", bbox_inches="tight")
    plt.close(fig)


def model_comparison_figure():
    rows = list(csv.DictReader((TRAINAUG / "metrics.csv").open(encoding="utf-8-sig")))
    models = ["base", "dice", "dice_guided", "dual", "dual_guided"]
    labels = ["base", "dice\n(StrataEdge-PSP)", "dice+\nRGB", "dual", "dual+\nRGB"]
    protos = ["square_single", "square_msflip", "center_single", "center_msflip"]
    proto_labels = ["full single", "full 10-view", "center single", "center 10-view"]
    data = {p: [float(next(r["mIoU"] for r in rows if r["model"] == m and r["protocol"] == p)) for m in models]
            for p in protos}

    x = np.arange(len(models))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (p, pl) in enumerate(zip(protos, proto_labels)):
        ax.bar(x + (i - 1.5) * width, data[p], width, label=pl)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("mIoU (%)")
    ax.set_ylim(82.5, 84.6)
    ax.legend(fontsize=8, ncol=4, frameon=False, loc="upper left")
    ax.set_title("trainaug 各模型与评测口径 mIoU 对比", fontsize=10)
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
