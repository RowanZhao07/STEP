"""Recompute the supplementary study from small per-image arrays. NumPy only."""

import argparse
from pathlib import Path

import numpy as np

from step.io import digest, write_json
from step.metrics import CLASSES
from step.paths import RESULTS, ROOT
from step.presets import FILES
from tools.verify import read, stats

REGIONS = ("grid", "b8", "outside")
EXTERNAL = ("coco", "coco_rem", "kitti")
GATE_TRANSFER = tuple("gates42_" + name for name in EXTERNAL)
GROUPS = ("voc", *EXTERNAL, "kitti_aspect", "gates42", "gates7", "gates_fixed", *GATE_TRANSFER)
N = 2000
SEED = 42


def weights(n):
    rng = np.random.default_rng(SEED)
    w = np.empty((N, n), np.float64)
    for i in range(N):
        w[i] = np.bincount(rng.integers(0, n, n), minlength=n)
    return w


def ious(t):
    hit, pred, actual = np.moveaxis(t, -2, 0)
    union = pred + actual - hit
    return 100.0 * hit / np.where(union > 0, union, np.nan)


def details(a):
    if np.any(a < 0) or np.any(a[:, 0] > a[:, 1]) or np.any(a[:, 0] > a[:, 2]):
        raise ValueError("Impossible class counts")
    np.testing.assert_array_equal(a[:, 1].sum(1), a[:, 2].sum(1))
    summed = a.sum(0)
    p = int(summed[2].sum())
    if p == 0:
        raise ValueError("No labeled samples")
    errors = int(p - summed[0].sum())
    iou = ious(summed)
    return dict(
        miou=float(np.nanmean(iou)),
        fg_miou=float(np.nanmean(iou[1:])),
        valid=p,
        images=int(np.count_nonzero(a[:, 2].sum(1))),
        errors=errors,
        pacc=100 * (1 - errors / p),
    )


def boundary_errors(a):
    """Disjoint error types and binary foreground IoU, after aggregating images."""
    hit, pred, truth = a
    false_fg = int(truth[0] - hit[0])
    missed_fg = int(pred[0] - hit[0])
    confused = int(truth.sum() - hit.sum() - false_fg - missed_fg)
    if min(false_fg, missed_fg, confused) < 0:
        raise ValueError("Inconsistent foreground / background counts")
    positive = int(truth[1:].sum())
    iou = 100 * (positive - missed_fg) / (positive + false_fg)
    return dict(
        background_as_fg=false_fg, fg_as_background=missed_fg, wrong_fg_label=confused, binary_fg_iou=iou
    )


def foreground_gain(base, variant):
    """Average foreground-class gains, with a one-class-at-a-time sensitivity check."""
    np.testing.assert_array_equal(base[2], variant[2])
    # Only drop IoU terms from the mean. Keep all background-related FP and FN.
    use = base[2, 1:] > 0
    delta = (ious(variant)[1:] - ious(base)[1:])[use]
    if len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("Expected at least two observed foreground classes")
    leave_one_out = (delta.sum() - delta) / (len(delta) - 1)
    return dict(
        classes=len(delta),
        improved=int((delta > 0).sum()),
        mean_pp=float(delta.mean()),
        min_leave_one_out_pp=float(leave_one_out.min()),
    )


def film_statistics(checkpoint):
    """Partition squared modulation values into a constant and a zero-mean positional term."""
    out = {}
    for name in ("gamma", "beta"):
        entry = checkpoint["film"][name]
        dc, varying = entry["mean_rms"], entry["varying_rms"]
        if not (np.isfinite([dc, varying]).all() and min(dc, varying) >= 0):
            raise ValueError("Invalid modulation magnitudes")
        if checkpoint["arch"] == "no_coord" and varying > 1e-6:
            raise ValueError("The constant coordinate input produced a spatially varying modulation")
        total = dc**2 + varying**2
        out[name] = dict(**entry, constant_pct=100 * dc**2 / total if total else None)
    return out


def fscore(t):
    ph, pn, rh, rn = np.moveaxis(t, -1, 0)
    den = ph * rn + rh * pn
    return 200.0 * ph * rh / np.where(den > 0, den, 1)


def difference(x, samples):
    return dict(pp=float(x), ci95=np.percentile(samples, (2.5, 97.5)).tolist())


def compare(summary, samples, names, multipliers, regions):
    result = {}
    for region in regions:
        keys = [n + "__" + region for n in names]
        value = sum(m * summary[k] for m, k in zip(multipliers, keys))
        draws = sum(m * samples[k] for m, k in zip(multipliers, keys))
        result[region] = difference(value, draws)
    return result


def read_counts(root):
    meta = read(root / "run.json")
    path = root / "counts.npz"
    if digest(path) != meta["counts_sha256"]:
        raise ValueError(f"Damaged per-image counts in {root}")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    n = meta["images"]
    for name, a in data.items():
        if len(a) != n:
            raise ValueError(name)
    return meta, data


def validate_inputs(root, meta, arrays):
    """Check image ordering, original checkpoints and selection rules before summarizing."""
    ds = root.name
    if (meta["batch"], meta["size"]) != (8, 640):
        raise ValueError("The study uses 640 px images and batches of eight")
    if ds in ("voc", "gates42", "gates7", "gates_fixed"):
        audit = read(RESULTS / "audit.json")["val"]
        if meta["images"] != 1449 or meta["ids_sha256"] != audit["ids_sha256"]:
            raise ValueError("Unexpected VOC validation images")
        with np.load(RESULTS / "experiments/query4/raw_counts.npz") as source:
            model = "query4" if ds == "voc" else "shared"
            for old, new in (("grid", "grid"), ("edge", "b8")):
                ref = stats(source[old])
                a = arrays[f"{model}__{new}"]
                np.testing.assert_array_equal(a[:, 2], ref[:, 2])
                if ds in ("gates42", "gates_fixed"):
                    np.testing.assert_array_equal(a, ref)
        if ds == "gates_fixed":
            origin = read(RESULTS / "experiments/query4/eval_raw.json")
            if meta["checkpoints"]["shared"]["sha256"] != origin["checkpoint_sha256"]:
                raise ValueError("Inconsistent fixed-gate reference")
            if set(meta["interventions"]) != {
                "none",
                "shift",
                "residual",
                "drop_shift",
                "drop_residual",
                "drop_both",
            }:
                raise ValueError("Missing gate interventions")
            for mode in meta["interventions"]:
                for region in ("grid", "b8"):
                    np.testing.assert_array_equal(
                        arrays[f"{mode}__{region}"][:, 2], arrays[f"shared__{region}"][:, 2]
                    )
            return
    else:
        source = ds.removesuffix("_aspect").removeprefix("gates42_")
        size = 200 if source == "kitti" else 5000
        audit = read(root.parent / "transfer.json")["datasets"][source]
        if meta["images"] != size or audit["images"] != size or meta["ids_sha256"] != audit["id_sha256"]:
            raise ValueError(f"Unexpected images for {ds}")
        if ds in GATE_TRANSFER:
            controls = read(root.parent / "gates42" / "run.json")
            if any(meta[key] != controls[key] for key in ("checkpoints", "lookup")):
                raise ValueError("External gate controls do not match the VOC checkpoints")
            primary, reference = read_counts(root.parent / source)
            if primary["ids_sha256"] != meta["ids_sha256"]:
                raise ValueError(source)
            for region in ("grid", "b8"):
                np.testing.assert_array_equal(arrays["shared__" + region], reference["query4__" + region])
            return
    if not ds.startswith("gates"):
        for name in FILES:
            ref = read(RESULTS / "experiments" / name / "eval_raw.json")
            chk = meta["checkpoints"][name]
            if chk["sha256"] != ref["checkpoint_sha256"] or chk["epoch"] != ref["epoch"]:
                raise ValueError(f"Wrong checkpoint for {name}")
        return

    reference = read(RESULTS / "experiments/query4/config.json")
    source_files = None
    for label, key in meta["lookup"].items():
        mode = label.removesuffix("_e40")
        folder = root / "training" / mode
        checkpoint = meta["checkpoints"][key]
        if ds == "gates42" and mode == "shared":
            origin = read(RESULTS / "experiments/query4/eval_raw.json")
            if checkpoint["sha256"] != origin["checkpoint_sha256"] or checkpoint["epoch"] != 40:
                raise ValueError("Incorrect shared control")
            continue
        cfg = read(folder / "config.json")
        sources = read(folder / "sources.json")
        if source_files is None:
            source_files = sources
        if source_files != sources:
            raise ValueError("Training sources changed across gate runs")
        fields = (
            "arch",
            "name",
            "depth",
            "size",
            "epochs",
            "batch",
            "val_batch",
            "lr",
            "bb_lr",
            "decay",
            "wd",
            "warmup",
            "clip",
            "stride",
            "dice",
            "edge",
            "aug",
            "no_cache",
            "train",
            "val",
            "backbone_sha256",
        )
        if any(cfg[k] != reference[k] for k in fields):
            raise ValueError(f"Non-matched gate protocol for {mode}")
        if cfg["gate"] != mode or checkpoint["gate"] != mode or ds != f"gates{cfg['seed']}":
            raise ValueError(mode)
        if cfg["params"] != reference["params"] + 33 * (mode == "separate"):
            raise ValueError("Unexpected trainable parameter count")
        h = read(folder / "history.json")
        if [row["epoch"] for row in h] != list(range(1, 61)) or any(row["steps"] != 244 for row in h):
            raise ValueError("Incomplete training")
        expected = h[39] if label.endswith("_e40") else max(h, key=lambda row: row["mIoU"])
        value = details(arrays[key + "__grid"])["miou"]
        if checkpoint["epoch"] != expected["epoch"] or abs(value - expected["mIoU"]) > 0.01:
            raise ValueError(f"Wrong checkpoint for {label}")


def summarize_group(root):
    meta, arrays = read_counts(root)
    validate_inputs(root, meta, arrays)
    n = meta["images"]
    dataset = root.name
    w = weights(n)
    names = sorted(k.split("__")[0] for k in arrays if k.endswith("__grid"))
    output = dict(images=n, scores={}, delta={}, coverage={}, transitions={}, gate_maps={})
    output["boundary_errors"] = {}
    point, draws, targets = {}, {}, {}
    for name in names:
        prefix = name + "__"
        scores = {}
        grid = arrays[prefix + "grid"]
        band8 = arrays[prefix + "b8"]
        output["boundary_errors"][name] = boundary_errors(band8.sum(0))
        regions = dict(grid=grid, outside=grid - band8)
        last = None
        for width in meta["widths"]:
            key = "b" + str(width)
            if prefix + key not in arrays:
                continue
            regions[key] = arrays[prefix + key]
            if last is not None:
                regions[f"r{last}_{width}"] = regions[key] - regions["b" + str(last)]
            last = width
        for key, a in regions.items():
            k = prefix + key
            if a.shape != (n, 3, 21):
                raise ValueError(k)
            np.testing.assert_array_equal(targets.setdefault(key, a[:, 2]), a[:, 2])
            info = details(a)
            output["coverage"][key] = dict(
                pixels=info.pop("valid"), images=info.pop("images"), background=int(a[:, 2, 0].sum())
            )
            scores[key] = info
            point[k] = info["miou"]
            sums = (w @ a.reshape(n, -1)).reshape(N, 3, 21)
            draws[k] = np.nanmean(ious(sums), axis=1)
        if prefix + "contour" in arrays:
            k = prefix + "contour"
            a = arrays[k]
            ph, pn, rh, rn = a.sum(0)
            if np.any(a[:, 0] > a[:, 1]) or np.any(a[:, 2] > a[:, 3]):
                raise ValueError(k)
            np.testing.assert_array_equal(targets.setdefault("contour", a[:, 3]), a[:, 3])
            point[k] = float(fscore(a.sum(0)))
            scores["contour"] = dict(f1=point[k], precision=100 * ph / pn, recall=100 * rh / rn)
            draws[k] = fscore(w @ a)
        if prefix + "gate" in arrays:
            t = arrays[prefix + "gate"].sum(axis=0, dtype=np.float64)
            avg = t[:, 1:] / t[:, :1]
            output["gate_maps"][name] = dict(
                in_band=avg[0, :-1].tolist(),
                outside=avg[1, :-1].tolist(),
                mean_absolute_gap=avg[:, -1].tolist(),
            )
        output["scores"][name] = scores
    if not dataset.startswith("gates"):
        output["foreground_band"] = {
            model: foreground_gain(arrays["psp4__b8"].sum(0), arrays[model + "__b8"].sum(0))
            for model in ("query4", "no_coord4")
        }
        for name in names:
            if name == "psp4":
                continue
            # All probes compare to the unedited model. Both STEP checkpoints compare to PSPNet.
            ref = "no_coord4" if name.startswith("no_coord4_") else "query4"
            if name in FILES:
                ref = "psp4"
            keys = output["scores"][name].keys()
            output["delta"][f"{name}-{ref}"] = compare(point, draws, (name, ref), (1, -1), keys)
            repaired, spoiled = arrays[name + "__changes"].T
            a, b = arrays[ref + "__b8"], arrays[name + "__b8"]
            np.testing.assert_array_equal(repaired - spoiled, (b[:, 0] - a[:, 0]).sum(1))
            error_a, error_b = (output["boundary_errors"][label] for label in (ref, name))
            fg_net = sum(error_a[k] - error_b[k] for k in ("background_as_fg", "fg_as_background"))
            if fg_net + error_a["wrong_fg_label"] - error_b["wrong_fg_label"] != (repaired - spoiled).sum():
                raise ValueError("Boundary error decomposition mismatch")
            output["transitions"][name] = dict(
                reference=ref,
                repaired=int(repaired.sum()),
                spoiled=int(spoiled.sum()),
                binary_net=fg_net,
                improved=int(np.count_nonzero(repaired > spoiled)),
                worsened=int(np.count_nonzero(repaired < spoiled)),
            )
        output["delta"]["query4-no_coord4"] = compare(
            point, draws, ("query4", "no_coord4"), (1, -1), output["scores"]["query4"].keys()
        )
        if dataset == "voc":
            output["film"] = {
                name: film_statistics(meta["checkpoints"][name]) for name in ("query4", "no_coord4")
            }
            for name in FILES:
                with np.load(RESULTS / "experiments" / name / "raw_counts.npz") as released:
                    for key, old in (("grid", "grid"), ("b8", "edge")):
                        np.testing.assert_array_equal(arrays[f"{name}__{key}"], stats(released[old]))
            # Check for nonadditivity between detail flattening and RGB blur.
            output["delta"]["detail_blur_interaction"] = compare(
                point,
                draws,
                ("query4_flat_blur", "query4_flat_detail", "query4_blur", "query4"),
                (1, -1, -1, 1),
                REGIONS,
            )
    elif dataset == "gates_fixed":
        for mode in meta["interventions"]:
            output["delta"][mode + "-shared"] = compare(point, draws, (mode, "shared"), (1, -1), REGIONS)
        output["delta"]["interaction"] = compare(
            point, draws, ("shared", "shift", "residual", "none"), (1, -1, -1, 1), REGIONS
        )
    else:
        for suffix in ("", "_e40"):
            contrasts = {"shared-none": ("shared", "none")}
            if dataset == "gates42" or dataset in GATE_TRANSFER:
                contrasts.update(
                    {
                        "shared-shift": ("shared", "shift"),
                        "shared-residual": ("shared", "residual"),
                        "shift-none": ("shift", "none"),
                        "residual-none": ("residual", "none"),
                        "shared-separate": ("shared", "separate"),
                        "interaction": ("shared", "shift", "residual", "none"),
                    }
                )
            for key, items in contrasts.items():
                cols = [meta["lookup"][mode + suffix] for mode in items]
                factors = (1, -1) if len(items) == 2 else (1, -1, -1, 1)
                output["delta"][key + suffix] = compare(point, draws, cols, factors, REGIONS)
    return output, point, draws


def summary(root):
    result = dict(resamples=N, seed=SEED, groups={})
    previous = {}
    for name in GROUPS:
        folder = root / name
        if not (folder / "run.json").is_file():
            continue
        group, point, draws = summarize_group(folder)
        result["groups"][name] = group
        if name in ("coco", "kitti"):
            previous[name] = (point, draws)
        if name == "kitti_aspect" and "kitti" in result["groups"]:
            ordinary, a = read_counts(root / "kitti")
            padded, b = read_counts(folder)
            for key in ("images", "ids_sha256", "checkpoints"):
                if ordinary[key] != padded[key]:
                    raise ValueError("KITTI input mismatch")
            for region in ("grid", "b8"):
                tag = "psp4__" + region
                np.testing.assert_array_equal(a[tag][:, 2], b[tag][:, 2])
        if name == "coco_rem" and "coco" in previous:
            for k in ("images", "ids_sha256", "checkpoints"):
                if read(root / "coco/run.json")[k] != read(folder / "run.json")[k]:
                    raise ValueError("Unmatched COCO inputs")
            audit = read(root / "transfer.json")["datasets"]
            if audit["coco"]["rgb_sha256"] != audit["coco_rem"]["rgb_sha256"]:
                raise ValueError("Different RGB images")
        paired = {
            "coco_rem": ("coco", "rem_minus_coco_gain"),
            "kitti_aspect": ("kitti", "aspect_minus_square_gain"),
        }
        if name in paired and paired[name][0] in previous:
            original, difference_key = paired[name]
            x0, d0 = previous[original]
            result[difference_key] = {}
            for model in ("query4", "no_coord4"):
                table = {}
                for metric in (*REGIONS, "contour"):
                    a, b = f"{model}__{metric}", f"psp4__{metric}"
                    table[metric] = difference(
                        (point[a] - point[b]) - (x0[a] - x0[b]),
                        (draws[a] - draws[b]) - (d0[a] - d0[b]),
                    )
                result[difference_key][model] = table
    if not result["groups"]:
        raise ValueError(f"No study results under {root}")
    return result


def by_class(folder, region):
    _, data = read_counts(folder)
    primary = "psp4__grid" in data
    names = list(FILES) if primary else [k.split("__")[0] for k in data if k.endswith("__" + region)]
    a = [data[name + "__" + region] for name in names]
    iou = [ious(c.sum(0)) for c in a]
    if primary:
        n = len(a[0])
        w = weights(n)
        samples = [ious((w @ c.reshape(n, -1)).reshape(N, 3, 21)) for c in a]
    print("class/gt pixels/images", *names, "changes vs psp4 [95% intervals]" if primary else "")
    for i, label in enumerate(CLASSES):
        per_image = a[0][:, 2, i]
        if per_image.sum():
            contrasts = []
            if primary:
                for j in (1, 2):
                    difference_samples = samples[j][:, i] - samples[0][:, i]
                    lo, hi = np.nanpercentile(difference_samples, (2.5, 97.5))
                    contrasts.append(f"{iou[j][i] - iou[0][i]:+.2f} [{lo:+.2f},{hi:+.2f}]")
            print(
                label, per_image.sum(), np.count_nonzero(per_image), *[f"{x[i]:.2f}" for x in iou], *contrasts
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "results/study")
    p.add_argument("--save", action="store_true", help="Write summary.json in the study folder")
    p.add_argument("--classes", choices=GROUPS)
    p.add_argument("--region", choices=REGIONS[:2], default="b8")
    args = p.parse_args()
    if args.classes:
        by_class(args.root / args.classes, args.region)
        return
    result = summary(args.root)
    for key, group in result["groups"].items():
        print(f"\n{key} ({group['images']})    mIoU    band    outside    contour F1")
        for name, score in group["scores"].items():
            parts = [f"{score[k]['miou']:.3f}" for k in REGIONS]
            if "contour" in score:
                parts.append(f"{score['contour']['f1']:.3f}")
            print(f"{name:24}", "  ".join(parts))
        for name, delta in group["delta"].items():
            v = delta["b8"]
            print(f"{name:31} {v['pp']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
        for name, fg in group.get("foreground_band", {}).items():
            print(
                f"{name} foreground band: {fg['improved']}/{fg['classes']} improved, "
                f"{fg['mean_pp']:+.2f} pp, minimum excluding one class {fg['min_leave_one_out_pp']:+.2f} pp"
            )
    path = args.root / "summary.json"
    if args.save:
        write_json(path, result)
    elif path.is_file():

        def close(a, b):
            if isinstance(a, dict):
                if a.keys() != b.keys():
                    raise ValueError("Different summary fields")
                for k in a:
                    close(a[k], b[k])
            elif isinstance(a, (float, list)):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
            elif a != b:
                raise ValueError((a, b))

        close(result, read(path))
        print("Recorded summary verified.")


if __name__ == "__main__":
    main()
