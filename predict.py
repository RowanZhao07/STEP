"""Predict a VOC mask at the input image's original size."""

import argparse
from pathlib import Path

from PIL import Image

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="indexed VOC PNG")
    parser.add_argument("--checkpoint", type=Path, required=True, help="A trained 640 x 640 checkpoint")
    parser.add_argument(
        "--overlay", type=Path, help="Also render the semantic mask over the input RGB image"
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("Choose a .png for the indexed mask")
    paths = [x.resolve() for x in (args.image, args.output, args.overlay, args.checkpoint) if x]
    if len(set(paths)) != len(paths):
        parser.error("Input, checkpoint and output paths must be distinct")
    with Image.open(args.image) as image:
        from step.inference import load_model, predict

        pred = predict(load_model(args.checkpoint)[0], image)
        if args.overlay:
            from step.visualization import render

            args.overlay.parent.mkdir(exist_ok=True, parents=True)
            render(image.convert("RGB"), pred).save(args.overlay)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pred.save(args.output, format="PNG")
