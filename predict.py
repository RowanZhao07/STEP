"""Predict a VOC mask at the input image's original size."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate_reference import center_crop, eval_views, interpolate, load_head, load_presence
from contour import refine
from adapt import apply_lora
from segmentor import resize
from voc_data import LAYERS, ROOT, SIZE, encoder, input_tensor


def palette():
    colors = []
    for label in range(256):
        rgb = [0, 0, 0]
        for bit in range(8):
            for channel in range(3):
                rgb[channel] |= ((label >> channel) & 1) << (7-bit)
            label >>= 3
        colors.extend(rgb)
    return colors


class Predictor:
    def __init__(self, name, run_root=ROOT / "runs"):
        name = {"strataedge-psp": "dice", "strataedge-psp-guided": "dice_guided"}.get(name, name)
        self.encoder = encoder()
        if name == "lora":
            self.encoder = apply_lora(self.encoder, run_root)
        self.guided = name in ("guided", "boundary_guided", "context_guided", "dice_guided", "dual_guided")
        head_name = {"guided": "adapted", "boundary_guided": "boundary", "context_guided": "context",
                     "dice_guided": "dice", "dual": "dice", "dual_guided": "dice"}.get(name, name)
        self.head = load_head(head_name, run_root)
        self.coarse = load_head("base", run_root) if name in ("dual","dual_guided") else None
        self.presence = load_presence(run_root) if head_name == "context" else None
        if name in ("adapted", "guided"):
            self.encoder.blocks[-2:].load_state_dict(
                torch.load(run_root / "adapted/tail.pt", weights_only=True))

    @torch.inference_mode()
    def __call__(self, image, tta=False, center=False):
        if center:
            image = center_crop(image.convert("RGB"), Image.Resampling.BILINEAR)
        width, height = image.size
        arr = np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
        x = input_tensor([arr])
        views = eval_views(tta)
        total = None
        for size, flip in views:
            inp = interpolate(x, (size, size)) if size != SIZE else x
            if flip:
                inp = inp.flip([-1])
            with torch.autocast("cuda"):
                levels = self.encoder.get_intermediate_layers(inp, n=LAYERS, reshape=True)
                stacked = torch.stack(levels, dim=1).half()
                logits = self.head(stacked)[0]
                scores = resize(logits.float(), (size, size))
                if self.coarse is not None:
                    coarse = resize(self.coarse(stacked)[0].float(), (size, size))
                    scores = ((coarse.softmax(1)+scores.softmax(1)) * .5).clamp_min(1e-30).log()
                if self.presence is not None:
                    scores = self.presence.condition(scores, levels[-1].half())
            if tta or self.guided:
                scores = scores.softmax(1)
            if flip:
                scores = scores.flip([-1])
            scores = interpolate(scores, (SIZE, SIZE))
            total = scores if total is None else total + scores
        scores = total / len(views)
        if self.guided:
            scores = refine(scores, x)
        full = resize(scores, (height, width))
        result = Image.fromarray(full.argmax(1)[0].byte().cpu().numpy())
        result.putpalette(palette())
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="indexed VOC PNG")
    parser.add_argument("--tta", action="store_true", help="average five scales and horizontal flips")
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--center", action="store_true", help="predict the reference 512x512 center crop")
    parser.add_argument("--model", choices=["base","fusion","boundary","augmented","adapted","guided",
                                            "boundary_guided","context","context_guided","dice","dice_guided",
                                            "dual", "dual_guided", "lora", "strataedge-psp",
                                            "strataedge-psp-guided"], default="strataedge-psp-guided")
    args = parser.parse_args()
    with Image.open(args.image) as image:
        pred = Predictor(args.model, args.run_root)(image, tta=args.tta, center=args.center)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pred.save(args.output, format="PNG")
