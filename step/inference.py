"""Single-view inference using the uncached DINOv3 forward path."""

import numpy as np
import torch
from PIL import Image

from step.data import Normalize
from step.models.model import StepModel
from step.models.segmentor import resize
from step.visualization import palette


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = state["net"]
    model = StepModel(net["arch"], net["depth"], net["size"], net.get("gate", "shared"))
    model.restore(net)
    return model.eval(), state["config"], state["epoch"], state["metrics"]


def forward_full(model, x):
    """Independent path using upstream get_intermediate_layers, without prefix caching."""
    with torch.autocast("cuda", dtype=torch.float16):
        selected = [*model.early, 11]
        features = model.vit.get_intermediate_layers(x, n=selected, reshape=False, norm=False)
        levels = []
        for i, tokens in zip(selected, features):
            norm = model.vit.norm if i == 11 else model.early_norm
            z = norm(tokens).transpose(1, 2).reshape(len(x), 384, model.side, model.side)
            levels.append(z.half())
        z = torch.stack(levels, dim=1)
        if model.arch == "base":
            logits, _ = model.head(z)
        else:
            logits, _ = model.head(z, x)
    return resize(logits.float(), (model.size, model.size))


def to_mask(ids):
    out = Image.fromarray(ids.astype(np.uint8))
    out.putpalette(palette())
    return out


@torch.inference_mode()
def predict(model, image):
    arr = np.array(image.convert("RGB").resize((model.size, model.size), Image.Resampling.BILINEAR))
    x = Normalize()(torch.from_numpy(arr)[None])
    scores = forward_full(model, x)
    ids = resize(scores, (image.height, image.width)).argmax(1)[0].byte().cpu().numpy()
    return to_mask(ids)
