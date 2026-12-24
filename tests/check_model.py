"""Check three downloaded checkpoints on the same RGB image without fitting or scoring."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from step.data import Normalize
from step.inference import forward_full, load_model, predict
from step.models.segmentor import resize
from step.paths import ROOT
from step.presets import FILES, MODELS
from tools.verify import verify


@torch.inference_mode()
def check(weights, image):
    verify(weights=weights)
    arr = np.array(image.resize((640, 640), Image.Resampling.BILINEAR))
    x = Normalize()(torch.from_numpy(arr)[None])
    for name, file in FILES.items():
        model, cfg, epoch, _ = load_model(weights / file)
        if (cfg["name"], model.arch, model.depth) != (name, MODELS[name], 4):
            raise ValueError(f"Wrong model for {file}")
        if sum(p.numel() for p in model.parameters() if p.requires_grad) != cfg["params"]:
            raise ValueError("Unexpected trainable parameter count")
        with torch.autocast("cuda"):
            scores, edge = model(x)
        if (edge is None) != (name == "psp4"):
            raise ValueError(f"Unexpected boundary head for {file}")
        logits = forward_full(model, x)
        torch.testing.assert_close(logits, resize(scores.float(), (640, 640)), atol=0.02, rtol=0.001)
        mask = predict(model, image)
        if mask.mode != "P" or mask.size != image.size or np.asarray(mask).max() > 20:
            raise ValueError(f"Invalid mask for {file}")
        print(f"{file}  epoch {epoch}  {mask.size}  OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT / "weights")
    args = p.parse_args()
    with Image.open(args.image) as image:
        check(args.weights, image.convert("RGB"))
