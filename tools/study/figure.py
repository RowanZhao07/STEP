"""Draw matched transfer effects or gate comparisons from the study summary."""

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt

from step.paths import ROOT


def draw(summary, out, audit, view="transfer"):
    # One axis per figure. Use the four square-input settings, not the KITTI aspect check.
    settings = (
        ("voc", "VOC 2012"),
        ("coco", "COCO 2017"),
        ("coco_rem", "COCO-ReM"),
        ("kitti", "KITTI"),
    )
    if view == "gates":
        settings = tuple(("gates42" if ds == "voc" else "gates42_" + ds, title) for ds, title in settings)
        rowspec = (("shared-none", "No gates", 0.52), ("shared-separate", "Two gates", -0.52))
        methods = (
            ("", "Best VOC epoch", "o", "#574588", 0.165),
            ("_e40", "Epoch 40", "s", "#087264", -0.165),
        )
        xlabel = "Shared gate minus alternative, 8 px band mIoU (percentage points)"
    elif view == "transfer":
        rowspec = (("grid", "Full image", 0.52), ("b8", "8 px band", -0.52))
        methods = (
            ("query4", "STEP-C", "o", "#126789", 0.165),
            ("no_coord4", "STEP-ZC", "s", "#B74D23", -0.165),
        )
        xlabel = "Change in mIoU relative to DINOv3 + PSPNet (percentage points)"
    else:
        raise ValueError(view)
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "Arial", "DejaVu Serif"],
            "font.size": 9,
            "text.color": "#172637",
            "xtick.color": "#233747",
            "ytick.color": "#233747",
            "axes.labelcolor": "#172637",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "step-study-" + view,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#667886",
            "legend.frameon": False,
        }
    )
    fig, ax = plt.subplots(figsize=(180 / 25.4, 102 / 25.4))
    fig.subplots_adjust(left=0.318, right=0.967, top=0.871, bottom=0.167)
    rows, categories, limits = [], [], [0.0]
    for i, (ds, title) in enumerate(settings):
        group = summary["groups"][ds]
        center = (3 - i) * 2.60
        ax.text(
            -0.467,
            center + 0.28,
            title,
            ha="left",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=9.3,
            fontweight="bold",
        )
        ax.text(
            -0.467,
            center - 0.32,
            f"n = {group['images']:,}",
            color="#485A69",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=8.3,
        )
        if i:
            ax.axhline(center + 1.3, color="#D6DFE4", lw=0.65, zorder=0)
        for region, label, offset in rowspec:
            y = center + offset
            rows.append(y)
            categories.append(label)
            for key, method, marker, color, dy in methods:
                if view == "gates":
                    data = group["delta"][region + key]["b8"]
                else:
                    data = group["delta"][key + "-psp4"][region]
                point = data["pp"]
                low, high = data["ci95"]
                if not (math.isfinite(point) and low <= point <= high):
                    raise ValueError((ds, key, region, data))
                limits.extend([low, high])
                ax.errorbar(
                    point,
                    y + dy,
                    xerr=[[point - low], [high - point]],
                    fmt=marker,
                    label=method if i == 0 and region == rowspec[0][0] else None,
                    ms=4.4,
                    mew=0.9,
                    color=color,
                    ecolor=color,
                    lw=1.15,
                    capsize=2.0,
                    markerfacecolor=color if marker == "o" else "white",
                    zorder=4,
                )
    ax.set_yticks(rows, labels=categories)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, width=0.65, pad=3)
    ax.set_ylim(-1.20, 9.0)
    spacing = 0.5 if view == "gates" else 1
    left = math.floor(min(limits) / spacing) * spacing
    right = math.ceil(max(limits) / spacing) * spacing
    ax.set_xlim(left, right)
    ax.set_xticks([left + i * spacing for i in range(round((right - left) / spacing) + 1)])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E9ED", linewidth=0.50)
    ax.axvline(0, ls=(0, (3, 2)), color="#475D6A", lw=0.9, zorder=2)
    ax.set_xlabel(xlabel, labelpad=7)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.47, 1.035),
        ncol=2,
        borderaxespad=0,
        handlelength=1.6,
        columnspacing=1.4,
        handletextpad=0.45,
    )
    ax.text(
        1.0,
        1.089,
        "95% paired bootstrap intervals",
        ha="right",
        va="center",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#485A69",
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.canvas.draw()
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        audit.mkdir(parents=True, exist_ok=True)
        require_matplotlib_panel_alignment(
            fig,
            json_out=str(audit / "alignment.json"),
            overlay_svg=str(audit / "alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
    svg = out.with_suffix(".svg")
    fig.savefig(svg, metadata={"Date": None})
    # Matplotlib leaves trailing spaces in multiline SVG path commands.
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    fig.savefig(out.with_suffix(".png"), dpi=360, facecolor="white")
    if audit:
        fig.savefig(audit / (view + ".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results/study/summary.json")
    parser.add_argument("--view", choices=("transfer", "gates"), default="transfer")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit", type=Path, help="Optional local directory for layout checks")
    args = parser.parse_args()
    dest = args.out or ROOT / "docs/figures" / args.view
    draw(json.loads(args.summary.read_text(encoding="utf-8")), dest, args.audit, args.view)
