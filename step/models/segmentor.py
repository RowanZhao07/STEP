"""PSPNet baseline and the boundary target shared by training and evaluation."""

from importlib.util import module_from_spec, spec_from_file_location

import torch
from torch import nn
from torch.nn import functional as F

from step.paths import SOURCE


def _load_psp():
    # Adding the upstream repository to sys.path would shadow STEP's train.py.
    path = SOURCE / "models.py"
    if not path.is_file():
        raise ImportError("Missing PSPNet sources. Run python -m tools.setup_backbone.")
    spec = spec_from_file_location("dinov3_pspnet_models", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PSPNetDecoder


PSPNetDecoder = _load_psp()


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class SegmentationHead(nn.Module):
    """Project the last DINOv3 feature grid to 21 VOC logits."""

    def __init__(self):
        super().__init__()
        self.psp = PSPNetDecoder()

    def forward(self, levels):
        last = levels[:, -1].contiguous(memory_format=torch.channels_last)
        return self.psp(last), None


def edge_band(labels, distance):
    """Mark both valid endpoints of a class change within the given axis-aligned distance."""
    band = torch.zeros_like(labels, dtype=torch.bool)
    for dim in (1, 2):
        dest = band.transpose(dim, -1)
        y = labels.transpose(dim, -1)
        for gap in range(1, distance + 1):
            a, b = y[..., :-gap], y[..., gap:]
            change = (a != b) & (a != 255) & (b != 255)
            dest[..., :-gap] |= change
            dest[..., gap:] |= change
    return band
