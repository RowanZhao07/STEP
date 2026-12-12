"""VOC semantic splits and frozen DINOv3 feature extraction."""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dinov3-pspnet"
if not (SOURCE / "dinov3/dinov3/hub/backbones.py").is_file():
    raise ImportError("Missing pinned DINOv3 source. Run python setup_backbone.py from the project directory.")
sys.path.insert(0, str(SOURCE / "dinov3"))
from dinov3.hub.backbones import dinov3_vits16

DATA = Path(os.environ.get("VOC_ROOT", ROOT / "data"))
WEIGHTS = ROOT / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
SHA = "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"
LAYERS = [2, 5, 8, 11]
SIZE = 512
CACHE = ROOT / "runs" / "features512"


def records(root, split):
    voc = next((p for p in (root / "images/VOCdevkit/VOC2012", root / "VOCdevkit/VOC2012", root)
                if (p / "ImageSets/Segmentation").is_dir()), None)
    if voc is None:
        raise FileNotFoundError(f"No ImageSets/Segmentation under {root}. Set VOC_ROOT to your VOC2012 data directory.")
    lists = {s: (voc / f"ImageSets/Segmentation/{s}.txt").read_text().split() for s in ("train", "val")}
    assert [len(set(lists[s])) for s in ("train", "val")] == [1464, 1449]
    assert len(lists["train"]) == 1464 and len(lists["val"]) == 1449
    assert set(lists["train"]).isdisjoint(lists["val"])
    folders = [voc / "JPEGImages", root / "images/train2012", root / "images/val2012"]
    rows = []
    for image_id in lists[split]:
        image = next((d / f"{image_id}.jpg" for d in folders if (d / f"{image_id}.jpg").is_file()), None)
        mask = voc / f"SegmentationClass/{image_id}.png"
        if image is None or not mask.is_file():
            raise FileNotFoundError(f"Missing JPEG or SegmentationClass mask for {split} ID {image_id} under {root}")
        rows.append((image_id, image, mask))
    return rows


def encoder():
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected DINOv3 checkpoint digest")
    model = dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.requires_grad_(False).cuda().eval()


def read_pair(row):
    _, image, mask = row
    with Image.open(image) as im, Image.open(mask) as seg:
        assert im.size == seg.size and seg.mode in ("P", "L"), row
        x = np.array(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        y = np.array(seg.resize((SIZE, SIZE), Image.Resampling.NEAREST))
        assert ((y <= 20) | (y == 255)).all(), row
    return x, y


def input_tensor(images):
    x = torch.as_tensor(np.stack(images), device="cuda").permute(0, 3, 1, 2).float() / 255
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mean) / std


@torch.inference_mode()
def prepare(root, batch, *, cache=CACHE, splits=("train", "val"), row_loader=records, metadata=None):
    cache.mkdir(parents=True, exist_ok=True)
    model = encoder()
    for split in splits:
        rows = row_loader(root, split)
        manifest = dict(ids=[r[0] for r in rows], layers=LAYERS, size=SIZE, sha256=SHA,
                        data=str(root.resolve()))
        manifest.update(metadata or {})
        done = cache / f"{split}.json"
        features_path = cache / f"{split}_features.npy"
        labels_path = cache / f"{split}_labels.npy"
        if done.exists() and features_path.is_file() and labels_path.is_file() and json.loads(done.read_text()) == manifest:
            continue
        done.unlink(missing_ok=True)
        progress = cache / f"{split}_progress.json"
        first = 0
        if progress.is_file() and features_path.is_file() and labels_path.is_file():
            state = json.loads(progress.read_text())
            if state["manifest"] == manifest:
                first = state["next_index"]
        mode = "r+" if first else "w+"
        features = np.lib.format.open_memmap(features_path, mode, np.float16,
                                            (len(rows), 4, 384, SIZE//16, SIZE//16))
        labels = np.lib.format.open_memmap(labels_path, mode, np.uint8,
                                          (len(rows), SIZE, SIZE))
        with ThreadPoolExecutor(8) as pool:
            for i in range(first, len(rows), batch):
                images, masks = zip(*pool.map(read_pair, rows[i:i+batch]))
                x = input_tensor(images)
                with torch.autocast("cuda", torch.float16):
                    levels = model.get_intermediate_layers(x, n=LAYERS, reshape=True)
                    if i == 0:
                        last = model.forward_features(x)["x_norm_patchtokens"].transpose(1, 2).reshape_as(levels[-1])
                        torch.testing.assert_close(levels[-1], last)
                features[i:i+len(x)] = torch.stack(levels, dim=1).half().cpu().numpy()
                labels[i:i+len(x)] = np.stack(masks)
                if (i-first) % (batch * 32) == 0:
                    print(split, i, "/", len(rows), flush=True)
                if metadata and ((i-first)//batch + 1) % 64 == 0:
                    features.flush()
                    labels.flush()
                    tmp = progress.with_suffix(".tmp")
                    tmp.write_text(json.dumps(dict(manifest=manifest, next_index=i+len(x))))
                    tmp.replace(progress)
        features.flush()
        labels.flush()
        del features, labels
        done.write_text(json.dumps(manifest))
        progress.unlink(missing_ok=True)
        print(split, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    prepare(args.data, args.batch)
