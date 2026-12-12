"""Draw instance detections and VOC semantic segmentation on one image."""
import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageOps
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import pil_to_tensor

from experiment import CLASSES
from predict import Predictor
from voc_data import ROOT

COCO_TO_VOC = {"airplane":"aeroplane", "motorcycle":"motorbike", "couch":"sofa",
               "potted plant":"pottedplant", "dining table":"diningtable", "tv":"tvmonitor"}
VOC_COLORS = ("#000000","#5bb4ff","#ffaf32","#c684ff","#2cd3b4","#ff5770","#d6d955",
              "#f68040","#ed7dcc","#81c655","#8f91ff","#28c2cd","#ffac9f","#ffb43f",
              "#b4e63a","#31c4ff","#59d86b","#de91fa","#d77954","#b19bff","#f3669d")


def color(index):
    if index < len(VOC_COLORS):
        return ImageColor.getrgb(VOC_COLORS[index])
    rgb = colorsys.hsv_to_rgb((index * .61803398875) % 1, .78, .98)
    return tuple(round(c*255) for c in rgb)


@torch.inference_mode()
def detect(image, threshold, voc_only, local_weights):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    if local_weights:
        model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
        model.load_state_dict(torch.load(local_weights, map_location="cpu", weights_only=True))
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    model = model.eval().cuda()
    # Keep the detector's internal pre-NMS cutoff consistent with low user thresholds.
    model.roi_heads.score_thresh = min(model.roi_heads.score_thresh, threshold)
    pred = model([pil_to_tensor(image).cuda().float()/255])[0]
    detections = []
    for box, label, score in zip(pred["boxes"].tolist(), pred["labels"].tolist(), pred["scores"].tolist()):
        if score < threshold:
            continue
        category = weights.meta["categories"][label]
        voc_name = COCO_TO_VOC.get(category, category)
        voc_id = CLASSES.index(voc_name) if voc_name in CLASSES[1:] else None
        if voc_only and voc_id is None:
            continue
        detections.append(dict(category=category, coco_id=label, voc_id=voc_id, confidence=score, xyxy=box))
    return detections


def render(image, mask, detections, opacity):
    label = np.asarray(mask)
    original = np.array(image)
    lookup = np.array([color(i) for i in range(21)], dtype=np.uint8)
    fg = label != 0
    original[fg] = np.rint((1-opacity)*original[fg] + opacity*lookup[label[fg]]).astype(np.uint8)
    result = Image.fromarray(original)
    draw = ImageDraw.Draw(result)
    scale = max(1, min(image.size)/420)
    line = max(2, round(3*scale))
    font = ImageFont.load_default(size=max(13, round(15*scale)))
    placed = []
    for det in detections:
        box = [max(0,min(size-1,round(v))) for v,size in zip(det["xyxy"],image.size*2)]
        x,y,r,b = box
        ink = color(det["voc_id"] if det["voc_id"] is not None else 21+det["coco_id"])
        draw.rectangle(box, outline=ink, width=line)
        caption = f'{det["category"]} {det["confidence"]:.1%}'
        left, top, right, bottom = draw.textbbox((0,0),caption,font=font)
        w,h = right-left+8, bottom-top+6
        x = max(0,min(x,image.width-w))
        # Prefer a free label position next to its own box.
        for yy in (y-h,y+line,b-h,b+1):
            yy = max(0,min(yy,image.height-h))
            if all(x+w <= a or c <= x or yy+h <= d or e <= yy for a,d,c,e in placed):
                break
        rect = (x,yy,x+w-1,yy+h-1)
        draw.rectangle(rect,fill=(22,25,29),outline=ink,width=1)
        draw.text((x+4-left,yy+3-top),caption,font=font,fill="white")
        placed.append(rect)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    p.add_argument("output",type=Path,help="RGB overlay PNG or JPEG")
    p.add_argument("--run-root",type=Path,default=ROOT/"runs/trainaug")
    p.add_argument("--model",choices=("base","dice","dice_guided","dual","dual_guided",
                                      "strataedge-psp","strataedge-psp-guided"),default="strataedge-psp-guided")
    p.add_argument("--threshold",type=float,default=.5,help="minimum COCO detection score")
    p.add_argument("--opacity",type=float,default=.42,help="foreground mask opacity")
    p.add_argument("--tta",action="store_true",help="ten-view segmentation")
    p.add_argument("--voc-only",action="store_true",help="show only detections corresponding to VOC's 20 objects")
    p.add_argument("--detector-weights",type=Path,help="local Torchvision Faster R-CNN R50 FPN V2 COCO_V1 state dict")
    p.add_argument("--mask",type=Path,help="also save an indexed VOC PNG")
    p.add_argument("--json",type=Path,help="also save scores and original-image xyxy coordinates")
    args = p.parse_args()
    if not (0 <= args.threshold <= 1 and 0 <= args.opacity <= 1):
        p.error("--threshold and --opacity must be within [0,1]")
    outputs = [path for path in (args.output,args.mask,args.json) if path]
    if len({x.resolve() for x in [args.image,*outputs]}) != len(outputs)+1:
        p.error("input image and output paths must be distinct")
    with Image.open(args.image) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    mask = Predictor(args.model,args.run_root)(image,tta=args.tta)
    detections = detect(image,args.threshold,args.voc_only,args.detector_weights)
    for path in outputs:
        path.parent.mkdir(parents=True,exist_ok=True)
    render(image,mask,detections,args.opacity).save(args.output)
    if args.mask:
        mask.save(args.mask,format="PNG")
    if args.json:
        payload = dict(width=image.width,height=image.height,segmentation=args.model,
                       segmentation_voc_ids=np.unique(mask).tolist(), detector="FasterRCNN_ResNet50_FPN_V2_COCO_V1",
                       threshold=args.threshold,detections=detections)
        args.json.write_text(json.dumps(payload,indent=2),encoding="utf8")
    print(f"{len(detections)} detections; {image.width}x{image.height}; saved {args.output}")


if __name__ == "__main__":
    main()
