"""Evaluate saved training checkpoints on the fixed VOC2012 validation cache."""
import argparse
import json
from pathlib import Path

import torch

from experiment import validate, write_json
from segmentor import SegmentationHead
from voc_data import CACHE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-dir", type=Path, default=ROOT / "runs/trainaug/dice")
    parser.add_argument("--val-cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=ROOT / "results_trainaug/convergence.json")
    args = parser.parse_args()
    history = json.loads((args.head_dir / "history.json").read_text())
    files = {int(p.stem.split("_")[-1]): p for p in args.head_dir.glob("check_epoch_*.pt")}
    files[len(history)] = args.head_dir / "head.pt"
    model = SegmentationHead("boundary").to(device="cuda", memory_format=torch.channels_last)
    rows = []
    for epoch, path in sorted(files.items()):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        scores = validate(model, "dice", 8, args.val_cache)
        row = dict(epoch=epoch, train_loss=history[epoch - 1]["loss"],
                   mIoU=scores["mIoU"], pAcc=scores["pAcc"], images=scores["images"])
        rows.append(row)
        print(row, flush=True)
    write_json(args.out, dict(protocol="cached 512x512 full image, single view",
                              selected_epoch=len(history), checkpoints=rows))


if __name__ == "__main__":
    main()
