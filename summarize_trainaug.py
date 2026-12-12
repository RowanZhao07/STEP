"""Export the trainaug results alongside the unchanged VOC-only reference metrics."""
import csv
import hashlib
import json
import shutil

import numpy as np

from experiment import CLASSES, write_json
from trainaug import OUT, RUN
from voc_data import ROOT, DATA, records

MODELS = ("base", "dice", "dice_guided", "dual", "dual_guided")
PROTOCOLS = ("square_single", "square_msflip", "native_single", "native_msflip", "center_single", "center_msflip")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def mean_iou(counts):
    hit, pred, gt = counts
    return 100 * np.mean(hit/(pred + gt - hit))


def main():
    scores, per_class, differences, intervals = [], [], [], []
    audit = read(OUT/"dataset_audit.json")
    assert audit["train_images"] == 10582 and audit["train_val_id_overlap"] == 0
    val_ids = (OUT/"val_ids.txt").read_text().splitlines()
    assert val_ids == [row[0] for row in records(DATA, "val")]
    for name in MODELS:
        folder = OUT/name
        folder.mkdir(parents=True, exist_ok=True)
        for protocol in PROTOCOLS:
            old = read(ROOT / "results" / name / f"{protocol}.json")
            new = read(RUN / name / f"{protocol}.json")
            cm = np.array(new["confusion"])
            np.testing.assert_array_equal(cm.sum(1), np.array(old["confusion"]).sum(1))
            np.testing.assert_allclose(mean_iou([cm.diagonal(),cm.sum(0),cm.sum(1)]), new["mIoU"])
            assert old["images"] == new["images"] == len(val_ids)
            scores.append([name, protocol, new["images"], new["mIoU"], new["pAcc"], new["mAcc"], new.get("boundary_band_mIoU","")])
            for cls in CLASSES:
                per_class.append([name, protocol, cls, new["IoU"][cls]])
            differences.append([name,protocol,old["mIoU"],new["mIoU"],new["mIoU"]-old["mIoU"],
                                new["pAcc"]-old["pAcc"],new["mAcc"]-old["mAcc"]])
            write_json(folder/f"{protocol}.json", new)
        if name in ("base","dice"):
            cfg = read(RUN/name/"config.json")
            assert cfg["train_images"] == 10582 and cfg["epochs"] == 16 and cfg["seed"] == 42
            cfg["head_sha256"] = hashlib.sha256((RUN/name/"head.pt").read_bytes()).hexdigest()
            write_json(folder/"config.json", cfg)
            shutil.copyfile(RUN/name/"history.json",folder/"history.json")
    # Paired sample differences use the same resampled validation IDs in both arms.
    for protocol in ("square_single","square_msflip","center_single","center_msflip"):
        indices = np.random.default_rng(42).integers(len(val_ids), size=(2000,len(val_ids)))
        def boot(folder, model):
            path = folder/model/f"{protocol}_counts.npy"
            if folder == RUN or path.is_file():
                c = np.load(path)
            else:
                with np.load(OUT/"voc1464_image_counts.npz") as reference:
                    c = reference[f"{model}__{protocol}"]
            assert c.shape == (len(val_ids),3,21)
            return np.array([mean_iou(c[ii].sum(0)) for ii in indices])
        new_base = boot(RUN, "base")
        for name in MODELS:
            new_scores = new_base if name=="base" else boot(RUN, name)
            old_scores = boot(ROOT/"runs", name)
            for contrast, delta in [("trainaug minus VOC for same model",new_scores-old_scores),
                                    ("model minus base on trainaug",new_scores-new_base)]:
                lo,hi = np.percentile(delta,[2.5,97.5])
                intervals.append([name,protocol,contrast,lo,hi])
    table(OUT/"metrics.csv", ["model","protocol","images","mIoU","pAcc","mAcc","boundary_band_mIoU"],scores)
    table(OUT/"per_class.csv",["model","protocol","class","IoU"],per_class)
    table(OUT/"vs_voc1464.csv",["model","protocol","voc1464_mIoU","trainaug_mIoU","mIoU_delta_pp","pAcc_delta_pp","mAcc_delta_pp"],differences)
    table(OUT/"paired_ci95.csv",["model","protocol","comparison","low_pp","high_pp"],intervals)
    print("Verified",len(scores),"trainaug metric rows against the VOC-only ground-truth class totals.")


if __name__ == "__main__":
    main()
