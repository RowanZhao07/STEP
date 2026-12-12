"""Prepare standard VOC2012 trainaug, with VOC labels taking precedence over SBD."""
import argparse
import hashlib
import io
import json
import os
import re
import tarfile
import time
from pathlib import Path
from urllib.request import Request, urlopen
import shutil

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat

from experiment import write_json
from voc_data import DATA, ROOT, records, prepare

URL = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz"
ARCHIVE_MD5 = "82b4d87ceb2ed10f6038a1cba92111cb"
# Sorted IDs in DrSleep/tensorflow-deeplab-resnet/dataset/train.txt, LF after each ID.
REFERENCE_SHA = "d1326bd532648d73bc4b1bd275434eba81930982dc7401a65a8cecb26c028e24"
OUT = ROOT / "results_trainaug"
RUN = ROOT / "runs/trainaug"


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def unpack(sbd):
    sbd.mkdir(parents=True, exist_ok=True)
    archive = sbd / "benchmark.tgz"
    if not archive.exists():
        part = archive.with_suffix(".tgz.part")
        with urlopen(Request(URL, headers={"Accept-Encoding": "identity"}), timeout=120) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=2**20)
        if digest(part, "md5") != ARCHIVE_MD5:
            raise ValueError("Incomplete SBD download or MD5 mismatch")
        part.replace(archive)
    if digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError(f"Unexpected MD5: {archive}")
    prepared = sbd / "semantic_png"
    marker = prepared / "complete.json"
    if marker.exists() and json.loads(marker.read_text()).get("archive_md5") == ARCHIVE_MD5:
        return prepared
    for d in ("img", "cls"):
        (prepared / d).mkdir(parents=True, exist_ok=True)
    file_counts = {"img": 0, "cls": 0}
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            match = re.fullmatch(r"benchmark_RELEASE/dataset/(?:(img|cls)/(\d{4}_\d{6})\.(jpg|mat)|(train|val)\.txt)", member.name)
            if not match:
                continue
            group, image_id, extension, split = match.groups()
            data = tf.extractfile(member).read()
            if split:
                (prepared / f"{split}.txt").write_bytes(data)
            elif group == "img" and extension == "jpg":
                (prepared / "img" / f"{image_id}.jpg").write_bytes(data)
                file_counts[group] += 1
            elif group == "cls" and extension == "mat":
                label = loadmat(io.BytesIO(data), variable_names=["GTcls"])["GTcls"][0,0]["Segmentation"]
                if label.ndim != 2 or not ((label <= 20) | (label == 255)).all() or label.dtype != np.uint8:
                    raise ValueError(f"Unexpected SBD labels: {image_id}")
                Image.fromarray(label).save(prepared / "cls" / f"{image_id}.png")
                file_counts[group] += 1
    if file_counts != {"img": 11355, "cls": 11355}:
        raise ValueError(f"Unexpected SBD archive contents: {file_counts}")
    write_json(marker, dict(archive_md5=ARCHIVE_MD5, **file_counts))
    return prepared


def run(args):
    start = time.monotonic()
    prepared = unpack(args.sbd)
    train = {r[0]: r for r in records(args.data, "train")}
    val = {r[0]: r for r in records(args.data, "val")}
    sbd_sets = [(prepared/f"{s}.txt").read_text().split() for s in ("train", "val")]
    sbd_ids = set(sbd_sets[0]) | set(sbd_sets[1])
    ids = sorted((set(train) | sbd_ids) - val.keys())
    id_text = "".join(f"{i}\n" for i in ids)
    if hashlib.sha256(id_text.encode()).hexdigest() != REFERENCE_SHA:
        raise ValueError("Constructed IDs differ from the public 10582-image trainaug reference.")
    rows = [train[i] if i in train else (i, prepared/"img"/f"{i}.jpg", prepared/"cls"/f"{i}.png") for i in ids]
    val_hashes = {digest(r[1], "sha256") for r in val.values()}
    duplicates = [i for i,image,_ in rows if digest(image, "sha256") in val_hashes]
    if duplicates or set(ids) & val.keys() or len(ids) != 10582:
        raise ValueError(f"Validation overlap or invalid count: {duplicates}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train_ids.txt").write_bytes(id_text.encode())
    (OUT / "val_ids.txt").write_bytes("".join(f"{i}\n" for i in val).encode())
    audit = dict(train_images=len(rows), val_images=len(val), voc_masks=len(train), additional_sbd_masks=len(rows)-len(train),
                 sbd_train=len(sbd_sets[0]), sbd_val=len(sbd_sets[1]), sbd_unique=len(sbd_ids),
                 sbd_ids_in_voc_val=len(sbd_ids & val.keys()), sbd_ids_in_voc_train=len(sbd_ids & train.keys()),
                 train_val_id_overlap=0, train_val_identical_jpeg_overlap=0, train_ids_sha256=REFERENCE_SHA,
                 val_ids_sha256=digest(OUT/"val_ids.txt","sha256"), sbd_archive_md5=ARCHIVE_MD5, sbd_url=URL,
                 mask_priority="VOC SegmentationClass, then SBD GTcls.Segmentation")
    write_json(OUT / "dataset_audit.json", audit)
    print(json.dumps(audit), flush=True)
    if not args.audit_only:
        torch.cuda.reset_peak_memory_stats()
        cache_start = time.monotonic()
        cache_done = all((args.cache / name).is_file() for name in
                         ("train.json", "train_features.npy", "train_labels.npy"))
        prepare(args.data, args.batch, cache=args.cache, splits=("train",), row_loader=lambda *_:rows,
                metadata=dict(protocol="VOC2012+SBD/trainaug", train_ids_sha256=REFERENCE_SHA, sbd_md5=ARCHIVE_MD5))
        if not cache_done or not (OUT/"feature_extraction.json").exists():
            write_json(OUT/"feature_extraction.json", dict(seconds=time.monotonic()-cache_start,
                       preparation_seconds=cache_start-start,batch=args.batch,
                       peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sbd", type=Path, default=Path(os.environ.get("SBD_ROOT", ROOT/"runs/sbd")))
    p.add_argument("--cache", type=Path, default=RUN/"features512")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--audit-only", action="store_true")
    run(p.parse_args())
