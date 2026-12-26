"""Prepare and audit external evaluation inputs, with no training or prediction step."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from step.io import digest, write_json
from step.paths import DATA, RUN_ROOT
from step.voc import records

# COCO category IDs in VOC foreground order, following TorchVision's segmentation reference.
COCO_IDS = (5, 2, 16, 9, 44, 6, 3, 17, 62, 21, 67, 18, 19, 4, 1, 64, 20, 63, 7, 72)
COCO_NAMES = (
    "airplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "dining table",
    "dog",
    "horse",
    "motorcycle",
    "person",
    "potted plant",
    "sheep",
    "couch",
    "train",
    "tv",
)
COCO_TO_VOC = {c: i for i, c in enumerate(COCO_IDS, 1)}
# Use official non-void Cityscapes label IDs. Compare five foreground categories.
CITY_VALID = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)
KITTI_TO_VOC = {24: 15, 25: 15, 26: 7, 28: 6, 32: 14, 33: 2}
KITTI_CLASSES = (0, 2, 6, 7, 14, 15)
KITTI_TARGET = np.full(256, 255, dtype=np.uint8)
KITTI_TARGET[list(CITY_VALID)] = 0
for _label, _voc in KITTI_TO_VOC.items():
    KITTI_TARGET[_label] = _voc
KITTI_PRED = np.zeros(21, dtype=np.uint8)
KITTI_PRED[list(KITTI_CLASSES)] = KITTI_CLASSES
ANNOTATIONS = {
    "coco": "coco/annotations/instances_val2017.json",
    "coco_rem": "coco_rem/instances_valrem.json",
}
CACHE = RUN_ROOT / "study" / "labels"


def read_annotations(path):
    source = json.loads(path.read_bytes())
    names = {c["id"]: c["name"] for c in source["categories"]}
    if tuple(names.get(i) for i in COCO_IDS) != COCO_NAMES:
        raise ValueError(f"Incorrect COCO category IDs in {path}")
    images = {f"{item['id']:012d}": (item["width"], item["height"]) for item in source["images"]}
    if len(images) != 5000 or len(source["images"]) != 5000:
        raise ValueError("Expected the complete COCO val2017 split")
    selected = defaultdict(list)
    for item in source["annotations"]:
        if item["category_id"] in COCO_TO_VOC:
            key = f"{item['image_id']:012d}"
            if key not in images:
                raise ValueError(key)
            selected[key].append(item)
    return (
        images,
        selected,
        dict(
            sha256=digest(path),
            instances=len(source["annotations"]),
            target_instances=sum(map(len, selected.values())),
            images_with_annotations=len(selected),
        ),
    )


def semantic(items, size):
    """Rasterize polygons, uncompressed crowd RLEs or compressed ReM RLEs at native size."""
    from pycocotools import mask as masks

    w, h = size
    target = np.zeros((h, w), dtype=np.uint8)
    for item in items:
        seg = item["segmentation"]
        if isinstance(seg, list):
            rle = masks.merge(masks.frPyObjects(seg, h, w))
        elif isinstance(seg["counts"], list):
            rle = masks.frPyObjects(seg, h, w)
        else:
            rle = seg
        if tuple(rle["size"]) != (h, w):
            raise ValueError("Mask and image dimensions differ")
        inside = masks.decode(rle).astype(bool)
        label = 255 if item["iscrowd"] else COCO_TO_VOC[item["category_id"]]
        target[inside] = np.where(target[inside] == 0, label, 255)
    return target


def image_key(im):
    """An exact decoded RGB key plus a small grayscale fingerprint to screen possible copies."""
    h = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
    gray = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
    return h, dhash, gray


def voc_keys(data, pool):
    def load(row):
        with Image.open(row[1]) as im:
            return (row[0], *image_key(im.convert("RGB")))

    return {split: list(pool.map(load, records(data, split))) for split in ("train", "val")}


def compare_keys(key, voc):
    h, fp, arr = key
    # Screening, not a guarantee of detecting near-duplicates, crops or geometric edits.
    matches = []
    for split, items in voc.items():
        for name, other, bits, ref in items:
            if h == other:
                matches.append([split, name, "exact"])
            elif (fp ^ bits).bit_count() <= 16 and np.abs(arr.astype(int) - ref).mean() <= 6:
                matches.append([split, name, "candidate"])
    return matches


def rgb_path(root, dataset, key):
    if dataset == "kitti":
        return root / "kitti/training/image_2" / f"{key}.png"
    return root / "coco/val2017" / f"{key}.jpg"


def label_path(folder, dataset, key):
    return folder / dataset / f"{key}.png"


def fingerprint(rows):
    return hashlib.sha256("\n".join(rows).encode("utf8")).hexdigest()


def prepare(root, data, cache, workers):
    from importlib.metadata import version

    indices, annotations, audit = {}, {}, {}
    for dataset, filename in ANNOTATIONS.items():
        indices[dataset], annotations[dataset], audit[dataset] = read_annotations(root / filename)
    if indices["coco"] != indices["coco_rem"]:
        raise ValueError("COCO and ReM have different image IDs or sizes")
    groups = {"coco": sorted(indices["coco"]), "kitti": [f"{i:06d}_10" for i in range(200)]}
    audit["kitti"] = {}
    for dataset in audit:
        (cache / dataset).mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(workers) as pool:
        voc = voc_keys(data, pool)
        for group, ids in groups.items():
            datasets = tuple(ANNOTATIONS) if group == "coco" else ("kitti",)

            def convert(key):
                path = rgb_path(root, group, key)
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    identity = image_key(rgb)
                    size = rgb.size
                if group == "coco" and indices[group][key] != size:
                    raise ValueError(f"Wrong RGB size for {key}")
                summary = {}
                for ds in datasets:
                    if ds == "kitti":
                        with Image.open(root / "kitti/training/semantic" / f"{key}.png") as src:
                            if src.mode not in ("L", "P") or src.size != size:
                                raise ValueError(key)
                            array = KITTI_TARGET[np.asarray(src)]
                    else:
                        array = semantic(annotations[ds].get(key, ()), size)
                    # Cached masks remain at native size. Nearest resizing happens at evaluation.
                    Image.fromarray(array).save(label_path(cache, ds, key), compress_level=1)
                    summary[ds] = (
                        hashlib.sha256(array.tobytes()).hexdigest(),
                        int(np.count_nonzero(array == 255)),
                        bool(np.any((array != 0) & (array != 255))),
                    )
                return identity[0], compare_keys(identity, voc), summary

            rows = []
            for j, row in enumerate(pool.map(convert, ids), 1):
                rows.append(row)
                if j % 500 == 0 or j == len(ids):
                    print(group, j, "/", len(ids), flush=True)
            for ds in datasets:
                audit[ds].update(
                    images=len(ids),
                    id_sha256=fingerprint(ids),
                    rgb_sha256=fingerprint([r[0] for r in rows]),
                    target_sha256=fingerprint([r[2][ds][0] for r in rows]),
                    native_void_pixels=sum(r[2][ds][1] for r in rows),
                    images_with_foreground=sum(r[2][ds][2] for r in rows),
                    voc_matches={key: r[1] for key, r in zip(ids, rows) if r[1]},
                )
    write_json(
        cache / "audit.json",
        dict(
            datasets=audit,
            pycocotools=version("pycocotools"),
            pillow=version("Pillow"),
            numpy=version("numpy"),
            coco_ids=COCO_IDS,
            kitti_valid=CITY_VALID,
            kitti_to_voc=KITTI_TO_VOC,
            kitti_classes=KITTI_CLASSES,
        ),
    )
    write_json(cache / "ids.json", groups)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--voc", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    prepare(args.root, args.voc, args.cache, args.workers)
