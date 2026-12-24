"""VOC label palette and overlays for semantic masks."""

import numpy as np
from PIL import Image, ImageColor

VOC_COLORS = (
    "#000000",
    "#5bb4ff",
    "#ffaf32",
    "#c684ff",
    "#2cd3b4",
    "#ff5770",
    "#d6d955",
    "#f68040",
    "#ed7dcc",
    "#81c655",
    "#8f91ff",
    "#28c2cd",
    "#ffac9f",
    "#ffb43f",
    "#b4e63a",
    "#31c4ff",
    "#59d86b",
    "#de91fa",
    "#d77954",
    "#b19bff",
    "#f3669d",
)


def palette():
    colors = []
    for label in range(256):
        rgb = [0, 0, 0]
        for bit in range(8):
            for channel in range(3):
                rgb[channel] |= ((label >> channel) & 1) << (7 - bit)
            label >>= 3
        colors.extend(rgb)
    return colors


def render(image, mask, opacity=0.42):
    label = np.asarray(mask)
    original = np.array(image)
    lookup = np.array([ImageColor.getrgb(c) for c in VOC_COLORS], dtype=np.uint8)
    fg = label != 0
    original[fg] = np.rint((1 - opacity) * original[fg] + opacity * lookup[label[fg]]).astype(np.uint8)
    return Image.fromarray(original)
