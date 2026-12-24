"""Recompute published VOC scores and paired intervals from per-image counts."""

import argparse
import json
from pathlib import Path

import numpy as np
from step.io import digest
from step.metrics import summarize
from step.paths import RESULTS
from step.presets import FILES, MODELS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stats(cm):
    return np.stack((cm.diagonal(axis1=1, axis2=2), cm.sum(1), cm.sum(2)), 1)


def bootstrap(counts, n=2000):
    """Pair images and sum class counts before dividing, as in dataset mIoU."""
    if not counts:
        return {}
    rows = len(next(iter(counts.values())))
    assert rows == 1449 and all(c.shape == (rows, 3, 21) for c in counts.values())
    rng = np.random.default_rng(42)
    weights = np.empty((n, rows), np.float64)
    for i in range(n):
        weights[i] = np.bincount(rng.integers(0, rows, rows), minlength=rows)
    samples = {}
    for name, values in counts.items():
        hit, col, row = (weights @ values.reshape(rows, -1)).reshape(n, 3, 21).transpose(1, 0, 2)
        union = col + row - hit
        samples[name] = np.nanmean(100 * hit / np.where(union > 0, union, np.nan), axis=1)
    return samples


def interval(samples, a, b):
    return np.percentile(samples[a] - samples[b], [2.5, 97.5]).tolist()


def verify(results=RESULTS, weights=None, resample=False):
    experiments = results / "experiments"
    found = {p.name for p in experiments.iterdir() if p.is_dir()}
    if found != set(MODELS):
        raise ValueError(f"Expected {list(MODELS)}, found {sorted(found)}")
    audit = read(results / "audit.json")
    latency = read(results / "latency.json")["measures"]
    sums = (results / "SHA256SUMS.txt").read_text().splitlines()
    expected = {file: sha for sha, file in (line.split() for line in sums)}
    if set(expected) != set(FILES.values()) or set(latency) != set(MODELS):
        raise ValueError("Unexpected checkpoint manifest")
    groups = {"grid": {}, "edge": {}}
    labels = {}
    scores = {}
    for name, arch in MODELS.items():
        folder = experiments / name
        cfg = read(folder / "config.json")
        best = read(folder / "best.json")
        hist = read(folder / "history.json")
        ev = read(folder / "eval_raw.json")
        sha = expected[FILES[name]]
        if weights is not None and digest(weights / FILES[name]) != sha:
            raise ValueError(f"Checkpoint hash mismatch for {name}")
        checks = dict(
            name=name,
            arch=arch,
            size=640,
            depth=4,
            epochs=60,
            seed=42,
            train=1464,
            val=1449,
            backbone_sha256=audit["backbone_sha256"],
        )
        if any(cfg[key] != val for key, val in checks.items()):
            raise ValueError(f"Unexpected training configuration for {name}")
        if [v["epoch"] for v in hist] != list(range(1, 61)):
            raise ValueError(f"Incomplete history for {name}")
        top = max(hist, key=lambda x: x["mIoU"])
        checks = dict(
            epoch=top["epoch"],
            checkpoint_sha256=sha,
            images=1449,
            size=640,
            valid_pixels=audit["val"]["valid_pixels"],
            depth=4,
            variant=arch,
            seed=42,
            grid="full_square",
            views=1,
            heads=1,
            tta=False,
            rgb_guided=False,
            edge_distance=8,
            split="val",
            batch_size=8,
            uncached=True,
        )
        if any(ev[key] != val for key, val in checks.items()) or best["epoch"] != ev["epoch"]:
            raise ValueError(f"Unexpected evaluation configuration for {name}")
        if latency[name]["sha256"] != sha or latency[name]["epoch"] != ev["epoch"]:
            raise ValueError(f"Unexpected latency checkpoint for {name}")
        np.testing.assert_allclose(best["mIoU"], top["mIoU"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(ev["mIoU"], top["mIoU"], atol=0.01, rtol=0)
        with np.load(folder / "raw_counts.npz", allow_pickle=False) as data:
            for region, group in groups.items():
                counts = data[region]
                if counts.shape != (1449, 21, 21) or np.any(counts < 0):
                    raise ValueError(f"Invalid {region} counts for {name}")
                group[name + ".raw"] = stats(counts)
                np.testing.assert_array_equal(counts.sum(2), labels.setdefault(region, counts.sum(2)))
                cm = counts.sum(0)
                values = summarize(cm)
                if region == "grid":
                    np.testing.assert_array_equal(cm, ev["confusion"])
                    for key in ("mIoU", "pAcc", "mAcc"):
                        np.testing.assert_allclose(values[key], ev[key], rtol=0, atol=1e-8)
                    np.testing.assert_equal(cm.sum(), ev["valid_pixels"])
                else:
                    np.testing.assert_equal(cm.sum(), ev["boundary_pixels"])
                    np.testing.assert_allclose(values["mIoU"], ev["boundary_band_mIoU"], rtol=0, atol=1e-8)
        scores[name] = (ev["mIoU"], ev["boundary_band_mIoU"])
    if resample:
        ref = read(results / "paired_ci95.json")
        np.testing.assert_equal([ref[k] for k in ("images", "resamples", "seed")], [1449, 2000, 42])
        for region, group in groups.items():
            samples = bootstrap(group)
            pairs = ref["ci95_pp"][region]
            np.testing.assert_equal(len(pairs), 3)
            for pair, values in pairs.items():
                np.testing.assert_allclose(interval(samples, *pair.split("-")), values, atol=1e-8, rtol=0)
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap", action="store_true", help="Recompute paired 95% intervals")
    p.add_argument("--weights", type=Path, help="Check SHA-256 for all three downloaded files")
    args = p.parse_args()
    for name, (miou, edge) in verify(weights=args.weights, resample=args.bootstrap).items():
        print(f"{name:12} mIoU {miou:.2f}%   boundary band {edge:.2f}%")
