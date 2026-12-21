#!/usr/bin/env python3
"""PC side (torchvision): write the 1000 ImageNet class names, one per line, for run_vgg16.py --classes.
    python fpga/scripts/export_imagenet_classes.py fpga/board/models/vgg16/classes.txt"""
import sys
from torchvision.models import VGG16_Weights
out = sys.argv[1] if len(sys.argv) > 1 else "classes.txt"
open(out, "w", encoding="utf-8").write("\n".join(VGG16_Weights.IMAGENET1K_V1.meta["categories"]) + "\n")
print("wrote", out)
