#!/usr/bin/env python3
"""ImageNet preprocessing with PIL + numpy only (no torch), identical to torchvision's VGG16_Weights.IMAGENET1K_V1
transforms for PIL input: resize shorter side to 256 (bilinear), centre-crop 224, /255, normalise mean/std."""
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR

def preprocess(path, crop=224):
    """-> float32 [3, crop, crop]"""
    img = Image.open(path).convert("RGB")
    resize = int(crop * 256 / 224)  
    w, h = img.size
    if w <= h: ow, oh = resize, int(resize * h / w)
    else:      oh, ow = resize, int(resize * w / h)
    img = img.resize((ow, oh), _BILINEAR)
    left, top = int(round((ow - crop) / 2.0)), int(round((oh - crop) / 2.0))
    img = img.crop((left, top, left + crop, top + crop))
    a = np.asarray(img, dtype=np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)

def quantize_input(x, x_scale):
    return np.clip(np.rint(x / x_scale), -127, 127).astype(np.int8)

def load_classes(path):
    try:
        return [l.rstrip("\n") for l in open(path, encoding="utf-8")]
    except (OSError, TypeError):
        return None

def softmax(z):
    z = np.asarray(z, dtype=np.float64); e = np.exp(z - z.max()); return e / e.sum()

def print_top5(logits, classes=None, indent="   "):
    p = softmax(logits)
    for r, k in enumerate(np.argsort(-np.asarray(logits))[:5], 1):
        name = classes[k] if classes and k < len(classes) else f"class {k}"
        print(f"{indent}{r}. {name:<32} {100 * p[k]:5.1f} %   (index {k})")
