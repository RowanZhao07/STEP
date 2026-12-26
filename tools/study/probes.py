"""Fixed-checkpoint counterfactuals. Every edit is local to one STEP head call."""

import math
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from step.models.query_head import geometry

PROBES = (
    "gray",
    "blur",
    "shuffle",
    "unit_guide",
    "flat_detail",
    "flat_blur",
    "zero_xy",
    "permute_xy",
    "mean_film",
    "no_film",
    "mean_gate",
)
# A fixed derangement in raster order, applied to each 4 x 4 sub-patch grid.
PERMUTATION = (10, 5, 13, 6, 12, 9, 15, 8, 3, 14, 1, 2, 0, 7, 11, 4)
SWITCHES = ("none", "shift", "residual", "drop_shift", "drop_residual", "drop_both")


def perturb_rgb(x, name, first):
    """x is ImageNet-normalized. No edit propagates to the transformer input."""
    if name == "gray":
        mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        luma = x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
        gray = ((x * std + mean) * luma).sum(1, keepdim=True)
        return (gray - mean) / std
    if name in ("blur", "flat_blur"):
        # A normalized linear filter commutes with per-channel normalization.
        t = torch.arange(-6, 7, device=x.device, dtype=torch.float32)
        kernel = (-0.5 * (t / 2).square()).softmax(0).expand(3, 1, 1, -1).contiguous()
        y = F.conv2d(F.pad(x, (6, 6, 0, 0), mode="reflect"), kernel, groups=3)
        return F.conv2d(F.pad(y, (0, 0, 6, 6), mode="reflect"), kernel.transpose(2, 3), groups=3)
    if name == "shuffle":
        b, c, h, w = x.shape
        tiles = x.reshape(b, c, h // 16, 16, w // 16, 16).permute(0, 2, 4, 1, 3, 5)
        tiles = tiles.reshape(b, -1, c, 16, 16)
        order = torch.stack(
            [
                torch.randperm(tiles.shape[1], generator=torch.Generator().manual_seed(42 + first + i))
                for i in range(b)
            ]
        ).to(x.device)
        tiles = tiles[torch.arange(b, device=x.device)[:, None], order]
        return tiles.reshape(b, h // 16, w // 16, c, 16, 16).permute(0, 3, 1, 4, 2, 5).reshape_as(x)
    return x


def offset_permutation(xy):
    c, h, w = xy.shape
    cells = xy.reshape(c, h // 4, 4, w // 4, 4).permute(0, 1, 3, 2, 4)
    permuted = cells.reshape(c, h // 4, w // 4, 16)[..., list(PERMUTATION)]
    return permuted.reshape_as(cells).permute(0, 1, 3, 2, 4).reshape_as(xy)


def spatial_mean(module, inputs, y):
    return y.float().mean((-2, -1), keepdim=True).to(y.dtype).expand_as(y)


def zeros(module, inputs, y):
    return torch.zeros_like(y)


def average_gate(module, inputs, y):
    p = y.float().sigmoid().mean((-2, -1), keepdim=True)
    return torch.logit(p, eps=1e-7).expand_as(y)


def switch(head, levels, image, mode):
    """Temporarily set multipliers to one or correction terms to zero, without changing weights."""
    if head.gate != "shared" or mode not in SWITCHES:
        raise ValueError(mode)
    with ExitStack() as hooks:
        if mode in ("none", "shift", "residual"):
            hooks.callback(setattr, head, "gate", head.gate)
            head.gate = mode
        if mode in ("drop_shift", "drop_both"):
            hooks.enter_context(head.shift.register_forward_hook(zeros))
        if mode in ("drop_residual", "drop_both"):
            hooks.enter_context(head.residual.register_forward_hook(zeros))
        return head(levels, image)[0]


def probe(head, levels, x, name, first):
    if name not in PROBES:
        raise ValueError(name)
    # Cache the exact same levels for every probe on this batch. The second
    # argument of QueryPSP reaches only self.rgb.
    image = perturb_rgb(x, name, first).contiguous(memory_format=torch.channels_last)
    with ExitStack() as hooks, torch.autocast("cuda", dtype=torch.float16):
        if name == "unit_guide":
            hooks.enter_context(head.guide.register_forward_hook(zeros))
        if name in ("flat_detail", "flat_blur"):
            for layer in head.adapters:
                hooks.enter_context(layer.register_forward_hook(spatial_mean))
        if name in ("zero_xy", "permute_xy"):
            alter = torch.zeros_like if name == "zero_xy" else offset_permutation

            def replace_offset(module, inputs):
                return inputs[0], alter(inputs[1])

            hooks.enter_context(head.query.register_forward_pre_hook(replace_offset))
        if name in ("mean_film", "no_film"):
            fn = spatial_mean if name == "mean_film" else zeros
            hooks.enter_context(head.query.film.register_forward_hook(fn))
        if name == "mean_gate":
            hooks.enter_context(head.edge.register_forward_hook(average_gate))
        return head(levels, image)[0]


@torch.inference_mode()
def modulation(head):
    """RMS of the learned position-dependent and constant FiLM terms over 16 positions."""
    xy, _ = geometry(1, 1, 4, next(head.parameters()).device)
    if head.arch == "no_coord":
        xy = torch.zeros_like(xy)
    phase = math.pi * xy
    features = torch.cat([xy, phase.sin(), phase.cos(), (2 * phase).sin(), (2 * phase).cos()], 0)
    gamma, beta = head.query.film(features[None]).chunk(2, 1)
    result = {}
    for name, value in [("gamma", gamma), ("beta", beta)]:
        dc = value.mean((-2, -1), keepdim=True)
        result[name] = dict(
            mean_rms=dc.square().mean().sqrt().item(), varying_rms=(value - dc).square().mean().sqrt().item()
        )
    return result
