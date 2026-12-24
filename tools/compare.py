"""Reproduce the README comparison from validation counts and recorded GPU measurements."""

import argparse

import numpy as np
from step.metrics import summarize
from step.paths import RESULTS
from step.presets import MODELS
from tools.verify import read, verify


def errors(counts):
    """Number of wrong predictions per image, excluding void pixels."""
    return counts.sum(axis=(1, 2)) - np.trace(counts, axis1=1, axis2=2)


def compare(results=RESULTS, resample=False):
    """Compare fixed checkpoints on identical validation images, always relative to psp4."""
    scores = verify(results=results, resample=resample)
    timings = read(results / "latency.json")["measures"]
    audit = read(results / "audit.json")["val"]
    rows = {}
    per_image = {}
    class_iou = {}
    for name in MODELS:
        folder = results / "experiments" / name
        with np.load(folder / "raw_counts.npz", allow_pickle=False) as data:
            grid, edge = data["grid"], data["edge"]
        if np.any(edge > grid):
            raise ValueError(f"Boundary counts exceed full-image counts for {name}")
        native = read(folder / "eval_raw.json")["native"]
        native_cm = np.asarray(native["confusion"], dtype=np.int64)
        np.testing.assert_equal(native_cm.sum(), audit["native_valid_pixels"])
        native_miou = summarize(native_cm)["mIoU"]
        np.testing.assert_allclose(native_miou, native["mIoU"], atol=1e-8, rtol=0)

        band = summarize(edge.sum(0))
        class_iou[name] = np.array(list(band["IoU"].values()))
        per_image[name] = errors(edge)
        timing = timings[name]
        rows[name] = dict(
            grid_miou=scores[name][0],
            boundary_miou=scores[name][1],
            outside_miou=summarize(grid.sum(0) - edge.sum(0))["mIoU"],
            native_miou=native_miou,
            boundary_accuracy=band["pAcc"],
            valid_pixels=int(grid.sum()),
            boundary_pixels=int(edge.sum()),
            eligible_images=int(np.count_nonzero(edge.sum(axis=(1, 2)))),
            grid_errors=int(errors(grid).sum()),
            boundary_errors=int(per_image[name].sum()),
            trainable=timing["tunable"],
            median_ms=timing["raw"]["median_ms"],
            peak_mib=timing["raw"]["peak_MiB"],
        )

    base = rows["psp4"]
    for name, row in rows.items():
        if name == "psp4":
            continue
        # Images without a boundary have zero errors for both models and cannot count as wins.
        wins = int(np.count_nonzero(per_image[name] < per_image["psp4"]))
        saved = base["boundary_errors"] - row["boundary_errors"]
        net = base["grid_errors"] - row["grid_errors"]
        row.update(
            improved_classes=int(np.count_nonzero(class_iou[name] > class_iou["psp4"])),
            improved_images=wins,
            improved_pct=100 * wins / row["eligible_images"],
            fewer_boundary_errors=saved,
            boundary_reduction_pct=100 * saved / base["boundary_errors"],
            fewer_grid_errors=net,
            boundary_share_of_net_pct=100 * saved / net if net > 0 else None,
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Also verify the paired intervals")
    rows = compare(resample=parser.parse_args().bootstrap)
    base = rows["psp4"]
    print(
        f"Boundary pixels: {base['boundary_pixels']:,} / {base['valid_pixels']:,} "
        f"({100 * base['boundary_pixels'] / base['valid_pixels']:.2f}%)"
    )
    print(f"{'Metric':<30}" + "".join(f"{name:>15}" for name in rows))
    for metric in rows["query4"]:
        cells = []
        for row in rows.values():
            x = row.get(metric)
            cells.append("-" if x is None else f"{x:,}" if isinstance(x, int) else f"{x:,.2f}")
        print(f"{metric:<30}" + "".join(f"{value:>15}" for value in cells))
