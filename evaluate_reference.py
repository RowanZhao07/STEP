"""Run released DeepLab weights or align DINO evaluation to the public center-crop protocol."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from experiment import histogram, summarize, write_json
from segmentor import SegmentationHead, edge_band, resize
from adapt import SharedEncoder, apply_lora
from contour import refine
from presence import PresenceHead
from voc_data import DATA, ROOT, SIZE, LAYERS, encoder, input_tensor, read_pair, records


def center_crop(image, interpolation):
    scale = SIZE / min(image.size)
    w, h = (round(v * scale) for v in image.size)
    x, y = (w - SIZE)//2, (h - SIZE)//2
    return image.resize((w, h), interpolation).crop((x, y, x + SIZE, y + SIZE))


def center_pair(row):
    _, path, mask = row
    with Image.open(path) as im, Image.open(mask) as seg:
        return (np.array(center_crop(im.convert("RGB"), Image.Resampling.BILINEAR)),
                np.array(center_crop(seg, Image.Resampling.NEAREST)))


def load_head(name, run_root=ROOT / "runs"):
    name = "boundary" if name == "context" else name
    variant = "boundary" if name in ("augmented", "adapted", "dice", "lora") else name
    model = SegmentationHead(variant).cuda().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(run_root / name / "head.pt", weights_only=True))
    return model


def load_presence(run_root=ROOT / "runs"):
    model = PresenceHead().cuda().eval()
    model.load_state_dict(torch.load(run_root / "presence/presence.pt", weights_only=True))
    return model


def load_deeplab():
    from torchvision.models.segmentation import DeepLabV3_ResNet101_Weights, deeplabv3_resnet101
    weights = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    path = ROOT / "runs" / weights.url.rsplit("/", 1)[1]
    if path.is_file():
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith("586e9e4e"):
            raise ValueError("Invalid DeepLab checkpoint")
        model = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=True)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    else:
        model = deeplabv3_resnet101(weights=weights)
    return model.cuda().eval().to(memory_format=torch.channels_last)


def interpolate(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=True)


def eval_views(tta):
    views = [(SIZE, False)]
    if tta:
        views += [(s, f) for s in (256, 384, 512, 640, 768)
                  for f in (False, True) if (s, f) != (SIZE, False)]
    return views


@torch.inference_mode()
def run(args):
    rows = records(args.data, "val")
    if args.deeplab:
        models = {"deeplab": load_deeplab()}
        views = [(SIZE, False)]
    else:
        paired = "adapted" in args.heads
        if paired:
            backbone = SharedEncoder()
            backbone.tail.load_state_dict(torch.load(args.run_root / "adapted/tail.pt", weights_only=True))
        else:
            backbone = encoder()
        lora_encoder = None
        if "lora" in args.heads:
            if args.heads == ["lora"]:
                backbone = apply_lora(backbone, args.run_root)
            else:
                lora_encoder = apply_lora(encoder(), args.run_root)
        models = {name: load_head(name, args.run_root) for name in args.heads}
        if args.dual:
            if not {"base", "dice"}.issubset(models):
                raise ValueError("--dual requires --heads base dice (additional heads are allowed)")
            models["dual"] = None
        views = eval_views(args.tta)
    guided_models = {k: v for k, v in (("adapted", "guided"), ("context", "context_guided"),
                                        ("boundary", "boundary_guided"), ("dice", "dice_guided"),
                                        ("dual", "dual_guided")) if k in models}
    presence = load_presence(args.run_root) if "context" in models else None
    names = list(models) + list(guided_models.values())
    meters = {(k, v): np.zeros((21, 21), np.int64) for k in names
              for v in (["single", "msflip"] if len(views) > 1 else ["single"])}
    bands = {k: np.zeros_like(v) for k, v in meters.items()}
    native = {k: np.zeros_like(v) for k, v in meters.items()}
    per_image = {k: [] for k in meters}

    def update(key, target, guess, band):
        for truth, pred in zip(target, guess):
            cm = histogram(truth, pred)
            meters[key] += cm
            per_image[key].append(np.stack([cm.diagonal(), cm.sum(0), cm.sum(1)]))
        bands[key] += histogram(target[band], guess[band])

    read = read_pair if args.grid == "square" else center_pair
    with ThreadPoolExecutor(6) as pool:
        for i in range(0, len(rows), args.batch):
            images, masks = zip(*pool.map(read, rows[i:i+args.batch]))
            x, y = input_tensor(images), np.stack(masks)
            band = edge_band(torch.from_numpy(y).cuda(), 8).cpu().numpy()
            native_targets = []
            if args.grid == "square":
                for _, _, path in rows[i:i+len(x)]:
                    with Image.open(path) as mask:
                        native_targets.append(np.array(mask))
            probs = {}
            for size, flip in views:
                inp = interpolate(x, (size, size)) if size != SIZE else x
                if flip:
                    inp = inp.flip([-1])
                dual_probs = []
                with torch.autocast("cuda"):
                    if not args.deeplab:
                        if paired:
                            levels, tuned = backbone(inp)
                        else:
                            levels = torch.stack(backbone.get_intermediate_layers(inp, n=LAYERS, reshape=True), dim=1).half()
                        if lora_encoder is not None:
                            lora_levels = torch.stack(lora_encoder.get_intermediate_layers(inp, n=LAYERS, reshape=True), dim=1).half()
                    for name, head in models.items():
                        if args.deeplab:
                            scores = head(inp)["out"].float()
                        elif name == "dual":
                            scores = ((dual_probs[0] + dual_probs[1]) * .5).clamp_min(1e-30).log()
                        else:
                            selected = tuned if name == "adapted" else levels
                            if name == "lora" and lora_encoder is not None:
                                selected = lora_levels
                            scores = resize(head(selected)[0].float(), (size, size))
                            if name == "context":
                                scores = presence.condition(scores, levels[:, -1])
                        if args.dual and name in ("base", "dice"):
                            dual_probs.append(scores.softmax(1))
                        if (size, flip) == (SIZE, False):
                            pred = scores.argmax(1).byte().cpu().numpy()
                            update((name, "single"), y, pred, band)
                            if name in guided_models:
                                guided = refine(scores.softmax(1), x)
                                update((guided_models[name], "single"), y, guided.argmax(1).byte().cpu().numpy(), band)
                            for j, truth in enumerate(native_targets):
                                guess = resize(scores[j:j+1], truth.shape).argmax(1)[0].byte().cpu().numpy()
                                native[name, "single"] += histogram(truth, guess)
                                if name in guided_models:
                                    guess = resize(guided[j:j+1], truth.shape).argmax(1)[0].byte().cpu().numpy()
                                    native[guided_models[name], "single"] += histogram(truth, guess)
                        if len(views) > 1:
                            p = scores.softmax(dim=1)
                            if flip:
                                p = p.flip([-1])
                            p = interpolate(p, (SIZE, SIZE))
                            if name in probs:
                                probs[name] += p
                            else:
                                probs[name] = p
            for name, p in probs.items():
                update((name, "msflip"), y, p.argmax(1).byte().cpu().numpy(), band)
                if name in guided_models:
                    guided = refine(p / len(views), x)
                    update((guided_models[name], "msflip"), y, guided.argmax(1).byte().cpu().numpy(), band)
                for j, truth in enumerate(native_targets):
                    guess = resize(p[j:j+1], truth.shape).argmax(1)[0].byte().cpu().numpy()
                    native[name, "msflip"] += histogram(truth, guess)
                    if name in guided_models:
                        guess = resize(guided[j:j+1], truth.shape).argmax(1)[0].byte().cpu().numpy()
                        native[guided_models[name], "msflip"] += histogram(truth, guess)
            if i % (32 * args.batch) == 0:
                print(args.grid, i, "/", len(rows), flush=True)
    for (name, mode), cm in meters.items():
        result = summarize(cm)
        result.update(grid=args.grid, images=len(rows), mode=mode,
                      boundary_band_mIoU=summarize(bands[name, mode])["mIoU"],
                      views=views if mode == "msflip" else [(SIZE, False)])
        folder = args.run_root / name
        folder.mkdir(exist_ok=True, parents=True)
        write_json(folder / f"{args.grid}_{mode}.json", result)
        np.save(folder / f"{args.grid}_{mode}_counts.npy", np.stack(per_image[name, mode]))
        if args.grid == "square":
            write_json(folder / f"native_{mode}.json", dict(**summarize(native[name, mode]), images=len(rows)))
        print(name, args.grid, mode, result["mIoU"], flush=True)


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", choices=["square", "center"], default="center")
    parser.add_argument("--heads", nargs="+", default=["base", "fusion", "boundary"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs", help="checkpoint and evaluation directory for this training protocol")
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--deeplab", action="store_true")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--dual", action="store_true", help="average the base and Dice heads on the same backbone")
    run(parser.parse_args())
