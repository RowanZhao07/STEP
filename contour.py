"""Fast RGB-guided probability refinement at the inference grid."""
import torch
from torch.nn import functional as F


@torch.autocast("cuda", enabled=False)
def refine(probability, normalized_rgb):
    # Fit a local RGB-to-probability affine model on a quarter-size grid.
    rgb = normalized_rgb.float() * normalized_rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    rgb = rgb + rgb.new_tensor([.485, .456, .406])[None, :, None, None]
    low = F.avg_pool2d(rgb, 4)
    p = F.avg_pool2d(probability, 4)
    batch, classes, height, width = p.shape

    def box(x):
        return F.avg_pool2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), 7, stride=1)

    mean_rgb, mean_p = box(low), box(p)
    outer = (low[:, :, None] * low[:, None, :]).reshape(batch, 9, height, width)
    cov = box(outer).view(batch, 3, 3, height, width) - mean_rgb[:, :, None] * mean_rgb[:, None, :]
    cross = (low[:, :, None] * p[:, None]).reshape(batch, 3*classes, height, width)
    rhs = box(cross).view(batch, 3, classes, height, width) - mean_rgb[:, :, None] * mean_p[:, None]
    # Invert the symmetric 3x3 RGB covariance with a fixed ridge of 0.05 squared.
    a, b, c = cov[:, 0, 0] + .0025, cov[:, 0, 1], cov[:, 0, 2]
    d, e, f = cov[:, 1, 1] + .0025, cov[:, 1, 2], cov[:, 2, 2] + .0025
    aa, ab, ac = d*f-e*e, c*e-b*f, b*e-c*d
    bb, bc, cc = a*f-c*c, b*c-a*e, a*d-b*b
    inv = torch.stack([aa, ab, ac, ab, bb, bc, ac, bc, cc], 1)
    inv = inv.view(batch, 3, 3, height, width) / (a*aa+b*ab+c*ac)[:, None, None]
    slope = torch.einsum("bijhw,bjkhw->bikhw", inv, rhs)
    intercept = mean_p - (slope * mean_rgb[:, :, None]).sum(1)

    def up(x):
        return F.interpolate(box(x), size=rgb.shape[-2:], mode="bilinear", align_corners=False)

    filtered = up(intercept)
    for channel in range(3):
        filtered += up(slope[:, channel]) * rgb[:, channel:channel+1]
    # Retain the semantic prediction where local RGB is uninformative.
    mixed = (.2 * probability + .8 * filtered).clamp_min(0)
    return mixed / mixed.sum(1, keepdim=True).clamp_min(1e-8)
