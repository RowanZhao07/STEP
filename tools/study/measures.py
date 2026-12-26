"""Per-image sufficient statistics for region IoU and foreground contour matching."""

import numpy as np

from step.metrics import confusion


def stats(y, pred):
    """Rows are true positives, predicted support, and actual support for each class."""
    cm = confusion(y, pred)
    return np.stack([cm.diagonal(), cm.sum(0), cm.sum(1)]).astype(np.int32)


def contours(labels, valid):
    """Mark the foreground side of a 4-connected label transition with its class ID."""
    edge = np.zeros(labels.shape, dtype=bool)
    for axis in (0, 1):
        y, v, e = (a.swapaxes(axis, 0) for a in (labels, valid, edge))
        transition = v[:-1] & v[1:] & (y[:-1] != y[1:])
        e[:-1] |= transition
        e[1:] |= transition
    return np.where(edge, labels, 0).astype(np.uint8)


def matches(a, b, radius):
    """Count boundary pixels in a that have a same-class neighbor in b, incl. diagonals."""
    i, j = np.nonzero(a)
    k = 2 * radius + 1
    neighborhoods = np.lib.stride_tricks.sliding_window_view(np.pad(b, radius), (k, k))
    hit = np.any(neighborhoods[i, j] == a[i, j, None, None], axis=(1, 2))
    return np.count_nonzero(hit), len(i)


def contour_counts(y, pred, radius=2):
    """Class-aware micro precision and recall numerators and denominators, per image."""
    valid = y != 255
    truth, guess = contours(y, valid), contours(pred, valid)
    return np.array([*matches(guess, truth, radius), *matches(truth, guess, radius)], np.int32)


def corrections(truth, old, new):
    """Wrong-to-right and right-to-wrong transitions on an already selected region."""
    a, b = old == truth, new == truth
    return np.array([np.count_nonzero(~a & b), np.count_nonzero(a & ~b)], np.int32)


def bands(labels, widths):
    """Extend the original axis-aligned endpoint sets in one pass, keeping all widths."""
    import torch

    if not widths or list(widths) != sorted(set(widths)) or widths[0] < 1:
        raise ValueError(widths)
    band = torch.zeros_like(labels, dtype=torch.bool)
    result = {}
    for gap in range(1, widths[-1] + 1):
        for axis in (1, 2):
            y, e = labels.transpose(axis, -1), band.transpose(axis, -1)
            a, b = y[..., :-gap], y[..., gap:]
            t = (a != b) & (a != 255) & (b != 255)
            e[..., :-gap] |= t
            e[..., gap:] |= t
        if gap in widths:
            result[gap] = band.cpu().numpy().copy()
    return result
