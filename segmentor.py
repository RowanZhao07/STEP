import sys

import torch
from torch import nn
from torch.nn import functional as F

from voc_data import SOURCE

sys.path.insert(0, str(SOURCE))
from models import PSPNetDecoder


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class SegmentationHead(nn.Module):
    """The original PSP head, optionally with layer fusion and subpatch refinement."""

    def __init__(self, variant):
        super().__init__()
        if variant not in ("base", "fusion", "boundary"):
            raise ValueError(variant)
        self.variant = variant
        self.psp = PSPNetDecoder()
        if variant != "base":
            self.adapters = nn.ModuleList(nn.Sequential(nn.Conv2d(384, 64, 1, bias=False),
                                                       nn.BatchNorm2d(64), nn.ReLU())
                                          for _ in range(3))
            self.mix = nn.Conv2d(64 * 3, 3, 1)
            self.project = nn.Conv2d(64, 384, 1, bias=False)
        if variant == "boundary":
            self.detail = nn.Sequential(nn.Conv2d(64 + 21, 16 * 16, 3, padding=1),
                                        nn.PixelShuffle(4), nn.BatchNorm2d(16), nn.ReLU())
            self.edge = nn.Conv2d(16, 1, 1)
            self.residual = nn.Conv2d(16, 21, 1)

    def forward(self, levels):
        last = levels[:, -1].contiguous(memory_format=torch.channels_last)
        if self.variant == "base":
            return self.psp(last), None
        maps = [adapter(levels[:, i].contiguous(memory_format=torch.channels_last))
                for i, adapter in enumerate(self.adapters)]
        weights = self.mix(torch.cat(maps, dim=1)).softmax(dim=1)
        detail = sum(x * weights[:, i:i+1] for i, x in enumerate(maps))
        coarse = self.psp(last + self.project(detail))
        if self.variant == "fusion":
            return coarse, None
        fine = self.detail(torch.cat([detail, coarse], dim=1))
        edge = self.edge(fine)
        logits = resize(coarse, fine.shape[-2:]) + edge.sigmoid() * self.residual(fine)
        return logits, edge[:, 0]


def edge_band(labels, distance):
    """Both endpoints of horizontal/vertical class transitions; ignore void endpoints."""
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
