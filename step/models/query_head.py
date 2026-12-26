"""STEP-C and STEP-ZC refine PSPNet logits at 4 × 4 query sites per patch.

See docs/protocol.md for the ViT-Up, PixelUp and FRED design references.
"""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from step.models.segmentor import PSPNetDecoder, resize


def conv(c_in, c_out, k=1, stride=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.GELU(),
    )


def geometry(h, w, scale, device):
    """Return query offsets in patch units and the normalized sampling grid (x, y)."""
    y = (torch.arange(h * scale, device=device, dtype=torch.float32) + 0.5) / scale
    x = (torch.arange(w * scale, device=device, dtype=torch.float32) + 0.5) / scale
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    delta = torch.stack([xx.frac() - 0.5, yy.frac() - 0.5], dim=0)
    grid = torch.stack([2 * xx / w - 1, 2 * yy / h - 1], dim=-1)
    return delta, grid


class LocalQuery(nn.Module):
    """Modulate nearest token features by the offset to their subpixel queries."""

    def __init__(self, width):
        super().__init__()
        self.film = nn.Sequential(nn.Conv2d(10, width, 1), nn.GELU(), nn.Conv2d(width, 2 * width, 1))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, tokens, offset):
        xy = offset[None]
        phase = math.pi * xy
        features = torch.cat([xy, phase.sin(), phase.cos(), (2 * phase).sin(), (2 * phase).cos()], 1)
        gamma, beta = self.film(features).chunk(2, dim=1)
        nearest = F.interpolate(tokens, size=offset.shape[-2:], mode="nearest")
        return nearest * (1 + gamma) + beta


class QueryPSP(nn.Module):
    """One PSP classifier, a stride-4 residual and a bounded learned sampling field."""

    def __init__(self, arch, gate="shared"):
        super().__init__()
        if arch not in ("query", "no_coord"):
            raise ValueError(arch)
        self.arch = arch
        if gate not in ("shared", "none", "shift", "residual", "separate"):
            raise ValueError(gate)
        self.gate = gate
        self.psp = PSPNetDecoder()
        self.adapters = nn.ModuleList(conv(384, 48) for _ in range(3))
        self.mix = nn.Conv2d(144, 3, 1)
        self.local = nn.Sequential(conv(48, 64, 3), nn.Conv2d(64, 48, 1))
        self.tokens = conv(48 + 21, 48)
        self.query = LocalQuery(48)
        self.rgb = nn.Sequential(conv(3, 24, 5, 2), conv(24, 24, 3, 2), conv(24, 24, 3))
        self.guide = nn.Conv2d(48, 24, 1)
        self.decode = nn.Sequential(conv(48 + 24 + 21, 48, 3), conv(48, 32, 3))
        self.edge = nn.Conv2d(32, 1, 1)
        self.shift = nn.Conv2d(32, 2, 1)
        self.residual = nn.Conv2d(32, 21, 1)
        for m in (self.shift, self.residual):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        if gate == "separate":
            # Same initialization and RNG stream. Gradients can then separate the heads.
            self.edge_residual = deepcopy(self.edge)

    def forward(self, levels, image):
        coarse = self.psp(levels[:, -1].contiguous(memory_format=torch.channels_last))
        maps = [
            layer(levels[:, i].contiguous(memory_format=torch.channels_last))
            for i, layer in enumerate(self.adapters)
        ]
        weights = self.mix(torch.cat(maps, dim=1)).softmax(1)
        detail = sum(m * weights[:, i : i + 1] for i, m in enumerate(maps))
        detail = detail + self.local(detail)
        keys = self.tokens(torch.cat([detail, coarse], 1))
        h, w = coarse.shape[-2:]
        offsets, grid = geometry(h, w, 4, coarse.device)
        if self.arch == "no_coord":
            # STEP-ZC zeros the relative coordinates before Fourier encoding. Sampling is still learned.
            offsets = torch.zeros_like(offsets)
        query = self.query(keys, offsets)
        rgb = self.rgb(image)
        rgb = rgb * (2 * self.guide(query).sigmoid())
        smooth = resize(coarse, query.shape[-2:])
        decoded = self.decode(torch.cat([query, rgb, smooth], 1))
        edge = self.edge(decoded)
        # Disabling a gate leaves the correction branch and edge supervision in place.
        gate = edge.float().sigmoid()
        shift_gate = 1.0 if self.gate in ("none", "residual") else gate
        residual_gate = 1.0 if self.gate in ("none", "shift") else gate
        supervision = edge[:, 0]
        if self.gate == "separate":
            second = self.edge_residual(decoded)
            residual_gate = second.float().sigmoid()
            supervision = torch.cat([edge, second], 1)
        shift = (0.75 * self.shift(decoded).float().tanh() * shift_gate).permute(0, 2, 3, 1)
        grid = grid[None] + shift * grid.new_tensor([2 / w, 2 / h])
        guided = F.grid_sample(coarse.float(), grid, padding_mode="border", align_corners=False)
        return guided + residual_gate * self.residual(decoded).float(), supervision
