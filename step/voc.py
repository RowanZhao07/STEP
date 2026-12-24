"""Official VOC segmentation splits and the shared DINOv3 initialization."""

import hashlib
import sys

import torch

from step.paths import SOURCE, WEIGHTS

SHA = "08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d"
# DINOv3 uses zero-based indices for transformer blocks 3, 6, 9 and 12.
LAYERS = [2, 5, 8, 11]


def records(root, split):
    """Read the official segmentation split from an extracted VOC archive."""
    voc = next(
        (
            p
            for p in (root / "images/VOCdevkit/VOC2012", root / "VOCdevkit/VOC2012", root)
            if (p / "ImageSets/Segmentation").is_dir()
        ),
        None,
    )
    if voc is None:
        raise FileNotFoundError(
            f"No ImageSets/Segmentation under {root}. Set VOC_ROOT to your VOC2012 data directory."
        )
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
            raise FileNotFoundError(
                f"Missing JPEG or SegmentationClass mask for {split} ID {image_id} under {root}"
            )
        rows.append((image_id, image, mask))
    return rows


def encoder():
    """Load the pinned ViT-S/16 initialization shared by all three models."""
    if not (SOURCE / "dinov3/dinov3/hub/backbones.py").is_file():
        raise ImportError("Missing DINOv3 sources. Run python -m tools.setup_backbone.")
    sys.path.insert(0, str(SOURCE / "dinov3"))
    try:
        from dinov3.hub.backbones import dinov3_vits16
    finally:
        sys.path.pop(0)
    if not WEIGHTS.is_file():
        raise FileNotFoundError(
            f"Missing ViT-S/16 weights at {WEIGHTS}. Set DINOV3_WEIGHTS to the .pth file."
        )
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Expected DINOv3 ViT-S/16 LVD-1689M weights with SHA-256 {SHA}.")
    model = dinov3_vits16(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.requires_grad_(False).cuda().eval()
