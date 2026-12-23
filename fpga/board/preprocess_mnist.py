#!/usr/bin/env python3
"""MNIST-style preprocessing with PIL + numpy only (no torch / OpenCV), for images of a single handwritten digit.

Follows how the MNIST digits were made: white digit on black, digit box scaled to fit 20 x 20 (aspect kept),
placed in a 28 x 28 frame with its centre of mass at the centre, then normalised with the MNIST mean / std.
A 28 x 28 image that already looks like MNIST (dark background) is used as it is.
"""
import numpy as np
from PIL import Image

MEAN, STD = 0.1307, 0.3081
_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS

def to_mnist_u8(path_or_img):
    """-> uint8 [28, 28], white digit on black"""
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    a = np.asarray(img.convert("L"), dtype=np.float32)
    if a.shape == (28, 28) and a.mean() < 128:
        return a.astype(np.uint8)
    if np.median(a) > 127: a = 255.0 - a                       # dark ink on light paper -> invert
    a = a - np.median(a)                                       # background to ~0
    a = np.clip(a * (255.0 / max(a.max(), 1.0)), 0, 255)
    a[a < 40] = 0                                              # paper texture / shadows
    ys, xs = np.nonzero(a > 0)
    if ys.size == 0: return np.zeros((28, 28), dtype=np.uint8)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape; s = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    d = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((nw, nh), _LANCZOS), dtype=np.float32)
    out = np.zeros((28, 28), dtype=np.float32)
    t, l = (28 - nh) // 2, (28 - nw) // 2
    out[t:t + nh, l:l + nw] = d
    m = out.sum()                                               # shift the centre of mass to (14, 14)
    if m > 0:
        cy = (out.sum(1) * np.arange(28)).sum() / m; cx = (out.sum(0) * np.arange(28)).sum() / m
        dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))
        out = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
    return np.clip(out, 0, 255).astype(np.uint8)

def preprocess(path, mean=MEAN, std=STD):
    """-> float32 [1, 28, 28]"""
    return ((to_mnist_u8(path).astype(np.float32) / 255.0 - mean) / std)[None]

def quantize_input(x, x_scale):
    return np.clip(np.rint(x / x_scale), -127, 127).astype(np.int8)

def ascii_digit(u8):
    """28 x 28 uint8 -> small text picture (to see on the console what the network got)"""
    ramp = " .:-=+*#%@"
    return "\n".join("".join(ramp[int(v) * (len(ramp) - 1) // 255] for v in row) for row in u8[::2])
