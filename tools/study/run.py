"""Score VOC interventions, gate checkpoints or paired external labels without training."""

import argparse
import ctypes
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from step.data import Normalize, batches, split_rows, val_batches
from step.inference import forward_full, load_model
from step.io import digest, write_json
from step.models.segmentor import edge_band, resize
from step.paths import DATA, RESULTS, ROOT, RUN_ROOT
from step.presets import FILES
from tools.study.data import CACHE, KITTI_PRED, fingerprint, label_path, rgb_path
from tools.study.measures import bands, contour_counts, corrections, stats
from tools.study.probes import PROBES, SWITCHES, modulation, probe, switch
from tools.study.report import read_counts
from tools.verify import read, stats as from_cm, verify

SIDE = 640
BATCH = 8
WIDTHS = (4, 8, 12, 16)


class Record:
    """One ordered array per variant and metric. Never store input images or logits."""

    def __init__(self):
        self.arrays = defaultdict(list)

    def add(self, name, labels, prediction, regions, *, reference=None, contour=False):
        values = self.arrays
        for i, (y, p) in enumerate(zip(labels, prediction)):
            values[name + "__grid"].append(stats(y, p))
            for width, masks in regions.items():
                idx = masks[i]
                truth, guess = y[idx], p[idx]
                values[f"{name}__b{width}"].append(stats(truth, guess))
                if width == 8 and reference is not None:
                    values[name + "__changes"].append(corrections(truth, reference[i][idx], guess))
            if contour:
                values[name + "__contour"].append(contour_counts(y, p))

    def save(self, out, ids, metadata):
        arrays = {k: np.stack(v) for k, v in self.arrays.items()}
        if not arrays or any(len(a) != len(ids) for a in arrays.values()):
            raise ValueError("Incomplete comparison")
        out.mkdir(parents=True, exist_ok=True)
        target = out / "counts.npz"
        tmp = out / "counts.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(target)
        write_json(
            out / "run.json",
            dict(
                **metadata,
                images=len(ids),
                ids_sha256=fingerprint(ids),
                size=SIDE,
                batch=BATCH,
                counts_sha256=digest(target),
                torch=str(torch.__version__),
                device=torch.cuda.get_device_name(),
            ),
        )


def describe(path, model, cfg, epoch):
    if cfg.get("smoke") or cfg["train"] != 1464 or cfg["val"] != 1449 or cfg["val_batch"] != BATCH:
        raise ValueError(f"Not a full VOC checkpoint: {path.name}")
    return dict(
        sha256=digest(path),
        epoch=epoch,
        arch=model.arch,
        gate=None if model.arch == "base" else model.gate,
        seed=cfg["seed"],
        params=cfg["params"],
    )


def original(weights):
    verify(weights=weights)
    models, details = {}, {}
    for name, filename in FILES.items():
        path = weights / filename
        model, cfg, epoch, _ = load_model(path)
        if cfg["name"] != name:
            raise ValueError(filename)
        models[name] = model
        details[name] = describe(path, model, cfg, epoch)
    return models, details


def normal(model, x):
    cache = {}

    def capture(module, inputs, result):
        cache["levels"] = inputs[0]
        cache["edge"] = result[1]

    with model.head.register_forward_hook(capture):
        pred = forward_full(model, x).argmax(1).byte().cpu().numpy()
    return pred, cache["levels"], cache["edge"]


def gate_counts(labels, edge):
    """At the supervised 160 x 160 grid: count, sum per head, and sum of absolute gaps."""
    tiny = labels[:, 2::4, 2::4]
    band = edge_band(tiny, 2)
    prob = (edge[:, None] if edge.ndim == 3 else edge).float().sigmoid()
    rows = []
    for mask in (band, (tiny != 255) & ~band):
        count = mask.sum((1, 2), keepdim=False)[:, None]
        sums = (prob * mask[:, None]).sum((2, 3))
        diff = ((prob[:, 0] - prob[:, -1]).abs() * mask).sum((1, 2))[:, None]
        rows.append(torch.cat((count, sums, diff), 1))
    return torch.stack(rows, 1).cpu().numpy()


def progress(step, total, start):
    if step % 50 == 0 or (step + 1) * BATCH >= total:
        print(f"{min(total, (step + 1) * BATCH)}/{total} {time.perf_counter() - start:.1f}s", flush=True)


def check_control(record, name):
    with np.load(RESULTS / "experiments" / name / "raw_counts.npz") as archive:
        for key, region in (("grid", "grid"), ("b8", "edge")):
            np.testing.assert_array_equal(record.arrays[f"{name}__{key}"], from_cm(archive[region]))


@torch.inference_mode()
def voc(args):
    rows = split_rows(args.data, "val")
    models, details = original(args.weights)
    meter, norm = Record(), Normalize()
    for name in ("query4", "no_coord4"):
        details[name]["film"] = modulation(models[name].head)
    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for j, (rgb, labels) in enumerate(val_batches(pool, rows, SIDE, BATCH)):
            x, y = norm(rgb), labels.cuda()
            regions = bands(y, WIDTHS)
            truth = labels.numpy()
            base = None
            for name, model in models.items():
                pred, levels, edge = normal(model, x)
                meter.add(name, truth, pred, regions, reference=base)
                if name == "psp4":
                    base = pred
                    continue
                meter.arrays[name + "__gate"].extend(gate_counts(y, edge))
                modes = PROBES if name == "query4" else ("no_film",)
                for mode in modes:
                    logits = probe(model.head, levels, x, mode, j * BATCH)
                    ids = resize(logits.float(), (SIDE, SIDE)).argmax(1).byte().cpu().numpy()
                    meter.add(name + "_" + mode, truth, ids, {8: regions[8]}, reference=pred)
                if j == 0:
                    with torch.autocast("cuda"):
                        clean = model.head(levels, x)[0]
                    recovered = resize(clean.float(), (SIDE, SIDE)).argmax(1).byte().cpu().numpy()
                    np.testing.assert_array_equal(pred, recovered)
                    if name == "no_coord4":
                        zero = probe(model.head, levels, x, "zero_xy", 0)
                        torch.testing.assert_close(zero, clean, rtol=0, atol=0)
            progress(j, len(rows), start)
    for name in FILES:
        check_control(meter, name)
    meter.save(
        args.out / "voc",
        [r[0] for r in rows],
        dict(
            checkpoints=details,
            widths=WIDTHS,
            control_matched=True,
            interventions={"query4": PROBES, "no_coord4": ["no_film"]},
        ),
    )


def external_inputs(root, cache, group, datasets, key, pad=False):
    with Image.open(rgb_path(root, group, key)) as im:
        size = im.size
        height = round(SIDE * im.height / im.width) if pad else SIDE
        if not 0 < height <= SIDE:
            raise ValueError("Expected landscape KITTI images")
        x = np.asarray(im.convert("RGB").resize((SIDE, height), Image.Resampling.BILINEAR))
        if pad:
            top = (SIDE - height) // 2
            x = np.pad(x, ((top, SIDE - height - top), (0, 0), (0, 0)))
    targets = []
    for dataset in datasets:
        with Image.open(label_path(cache, dataset, key)) as mask:
            if mask.size != size or mask.mode != "L":
                raise ValueError(key)
            targets.append(np.asarray(mask.resize((SIDE, SIDE), Image.Resampling.NEAREST)))
    if pad:
        return x, np.array([top, height]), *targets
    return x, *targets


def unpad(scores, layout):
    """Return to the same scoring grid as square resizing, before choosing the class."""
    return torch.cat(
        [resize(scores[i : i + 1, :, top : top + h, :], (SIDE, SIDE)) for i, (top, h) in enumerate(layout)]
    )


def transfer_controls(args, audit):
    """Score exactly the trained VOC controls. Never use target labels for selection."""
    source = read(args.out / "gates42" / "run.json")
    if audit != read(args.out / "transfer.json"):
        raise ValueError("The main transfer and gate controls must share the same data")
    models = {}
    for key, info in source["checkpoints"].items():
        if key == "shared":
            continue
        folder = args.training / "step640" / "experiments" / ("query4_" + info["gate"])
        path = folder / ("epoch40.pt" if key.endswith("_e40") else "best.pt")
        model, config, epoch, _ = load_model(path)
        if describe(path, model, config, epoch) != info:
            raise ValueError(f"Gate control changed: {key}")
        models[key] = model
    return models, dict(checkpoints=source["checkpoints"], widths=[8], lookup=source["lookup"])


@torch.inference_mode()
def transfer(args):
    if not args.root:
        raise ValueError("Specify --root with the external images used by tools.study.data")
    audit = read(args.cache / "audit.json")
    groups = read(args.cache / "ids.json")
    controls = args.task == "gate-transfer"
    if controls:
        models, meta = transfer_controls(args, audit)
    else:
        models, details = original(args.weights)
        meta = dict(checkpoints=details, widths=[8], contour_radius=2)
    norm = Normalize()
    pad = args.task == "aspect"
    for group in ("kitti",) if pad else ("coco", "kitti"):
        ids = groups[group]
        datasets = ("coco", "coco_rem") if group == "coco" else ("kitti",)
        meters = {ds: Record() for ds in datasets}
        for ds in datasets:
            info = audit["datasets"][ds]
            if info["id_sha256"] != fingerprint(ids):
                raise ValueError(f"Image order changed for {ds}")
            if controls:
                primary, data = read_counts(args.out / ds)
                if primary["ids_sha256"] != info["id_sha256"]:
                    raise ValueError(ds)
                if primary["checkpoints"]["query4"]["sha256"] != meta["checkpoints"]["shared"]["sha256"]:
                    raise ValueError("The shared control must be the original STEP-C")
                for region in ("grid", "b8"):
                    meters[ds].arrays["shared__" + region] = list(data["query4__" + region])
        start = time.perf_counter()
        print(group, flush=True)

        def one(key):
            return external_inputs(args.root, args.cache, group, datasets, key, pad)

        with ThreadPoolExecutor(4) as pool:
            for j, (rgb, *labels) in enumerate(batches(pool, ids, BATCH, one)):
                x = norm(rgb)
                predictions = {}
                if pad:
                    layout = labels.pop(0).tolist()
                    for i, (top, h) in enumerate(layout):
                        x[i, :, :top, :] = 0
                        x[i, :, top + h :, :] = 0
                for name, model in models.items():
                    scores = forward_full(model, x)
                    if pad:
                        scores = unpad(scores, layout)
                    ids640 = scores.argmax(1).byte().cpu().numpy()
                    del scores
                    predictions[name] = KITTI_PRED[ids640] if group == "kitti" else ids640
                for ds, target in zip(datasets, labels):
                    region = bands(target.cuda(), (8,))
                    for name, pred in predictions.items():
                        ref = predictions.get("psp4") if name != "psp4" else None
                        meters[ds].add(
                            name, target.numpy(), pred, region, reference=ref, contour=not controls
                        )
                progress(j, len(ids), start)
        for ds in datasets:
            name = ds + "_aspect" if pad else ds
            if controls:
                name = "gates42_" + ds
            meters[ds].save(args.out / name, ids, meta)
    if not pad and not controls:
        write_json(args.out / "transfer.json", audit)


@torch.inference_mode()
def gates(args):
    rows = split_rows(args.data, "val")
    out = args.out / f"gates{args.seed}"
    run = args.training / "step640" / "experiments"
    modes = ("none", "shift", "residual", "separate") if args.seed == 42 else ("shared", "none")
    names, details = {}, {}
    meter, norm = Record(), Normalize()
    if args.seed == 42:
        with np.load(RESULTS / "experiments/query4/raw_counts.npz") as counts:
            for region, key in (("grid", "grid"), ("b8", "edge")):
                meter.arrays["shared__" + region] = list(from_cm(counts[key]).astype(np.int32))
        names["shared"] = names["shared_e40"] = "shared"
        meta = read(RESULTS / "experiments/query4/eval_raw.json")
        if meta["epoch"] != 40 or meta["seed"] != args.seed:
            raise ValueError("STEP-C control changed")
        details["shared"] = dict(epoch=40, seed=42, gate="shared", sha256=meta["checkpoint_sha256"])
    for mode in modes:
        folder = run / ("query4" if mode == "shared" else f"query4_{mode}")
        history = read(folder / "history.json")
        if [r["epoch"] for r in history] != list(range(1, 61)):
            raise ValueError("Incomplete gate run")
        for key in ("config", "history", "sources"):
            write_json(out / "training" / mode / f"{key}.json", read(folder / f"{key}.json"))
        for checkpoint, label in (("best", mode), ("epoch40", mode + "_e40")):
            path = folder / f"{checkpoint}.pt"
            model, cfg, epoch, recorded = load_model(path)
            if cfg["seed"] != args.seed or cfg["gate"] != mode or model.gate != mode:
                raise ValueError(path)
            expected = max(history, key=lambda e: e["mIoU"])["epoch"] if checkpoint == "best" else 40
            if epoch != expected:
                raise ValueError(f"Unexpected epoch for {label}")
            if checkpoint != "best" and details[mode]["epoch"] == 40:
                names[label] = mode
                del model
                continue
            print(label, epoch, flush=True)
            names[label] = label
            details[label] = describe(path, model, cfg, epoch)
            start = time.perf_counter()
            with ThreadPoolExecutor(4) as pool:
                for j, (rgb, labels) in enumerate(val_batches(pool, rows, SIDE, BATCH)):
                    pred, _, edge = normal(model, norm(rgb))
                    y = labels.cuda()
                    meter.add(label, labels.numpy(), pred, bands(y, (8,)))
                    meter.arrays[label + "__gate"].extend(gate_counts(y, edge))
                    progress(j, len(rows), start)
            hit, col, row = np.sum(meter.arrays[label + "__grid"], axis=0)
            miou = (100 * hit / (col + row - hit)).mean()
            if abs(miou - recorded["mIoU"]) > 0.01:
                raise ValueError(f"Uncached score mismatch: {miou} vs {recorded['mIoU']}")
            del model
    meter.save(out, [r[0] for r in rows], dict(checkpoints=details, widths=[8], lookup=names))


@torch.inference_mode()
def switches(args):
    """Match training-time gate choices and remove correction terms in the released STEP-C."""
    rows = split_rows(args.data, "val")
    path = args.weights / FILES["query4"]
    model, cfg, epoch, _ = load_model(path)
    info = describe(path, model, cfg, epoch)
    if info["sha256"] != read(RESULTS / "experiments/query4/eval_raw.json")["checkpoint_sha256"]:
        raise ValueError("Gate interventions require the released STEP-C")
    meter, norm = Record(), Normalize()
    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for j, (rgb, labels) in enumerate(val_batches(pool, rows, SIDE, BATCH)):
            x, truth = norm(rgb), labels.numpy()
            region = bands(labels.cuda(), (8,))
            pred, levels, _ = normal(model, x)
            meter.add("shared", truth, pred, region)
            for mode in SWITCHES:
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = switch(model.head, levels, x, mode)
                ids = resize(logits.float(), (SIDE, SIDE)).argmax(1).byte().cpu().numpy()
                meter.add(mode, truth, ids, region)
            if j == 0:
                with torch.autocast("cuda", dtype=torch.float16):
                    clean = model.head(levels, x)[0]
                recovered = resize(clean.float(), (SIDE, SIDE)).argmax(1).byte().cpu().numpy()
                np.testing.assert_array_equal(pred, recovered)
            progress(j, len(rows), start)
    with np.load(RESULTS / "experiments/query4/raw_counts.npz") as counts:
        for region, key in (("grid", "grid"), ("b8", "edge")):
            np.testing.assert_array_equal(meter.arrays["shared__" + region], from_cm(counts[key]))
    meter.save(
        args.out / "gates_fixed",
        [r[0] for r in rows],
        dict(checkpoints={"shared": info}, widths=[8], interventions=SWITCHES, control_matched=True),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = {
        "voc": voc,
        "transfer": transfer,
        "aspect": transfer,
        "gates": gates,
        "gate-transfer": transfer,
        "switches": switches,
    }
    p.add_argument("task", choices=tasks)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    p.add_argument("--root", type=Path, help="External data root")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=RUN_ROOT / "study" / "results")
    p.add_argument("--training", type=Path, help="STEP_RUNS_ROOT used to train gate controls")
    p.add_argument("--seed", type=int, choices=(42, 7), default=42)
    args = p.parse_args()
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    if args.task in ("gates", "gate-transfer") and not args.training:
        p.error(f"{args.task} needs --training")
    if args.task == "gate-transfer" and args.seed != 42:
        p.error("Gate transfer uses the complete factorial with seed 42")
    torch.set_num_threads(3)
    tasks[args.task](args)


if __name__ == "__main__":
    main()
