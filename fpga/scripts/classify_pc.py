#!/usr/bin/env python3
"""
PC side: classify images with the bit-exact INTEGER model (what the board must reproduce) and, optionally, FP32 torch.

    python fpga/scripts/classify_pc.py --model fpga/board/vgg16/model --image cat.jpg dog.jpg --classes fpga/board/vgg16/model/classes.txt
    python fpga/scripts/classify_pc.py --model fpga/board/vgg16/model --image cat.jpg --fp32 --save-ref      # + torch comparison + ref for the board

--save-ref writes <model>/ref_<imagename>.npz (+ input_q_<imagename>.npy); on the board then run
  run_vgg16.py ... --input input_q_<imagename>.npy --ref ref_<imagename>.npz
to compare every layer of the NMC run with this reference.
--fp32 needs torch/torchvision and also checks that board/vgg16/preprocess.py reproduces torchvision's preprocessing.
"""
import argparse, os, sys
import numpy as np
_B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "board")
sys.path.insert(0, os.path.join(_B, "driver")); sys.path.insert(0, os.path.join(_B, "vgg16"))
import int_model as vi
from preprocess import preprocess, quantize_input, load_classes, print_top5

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--image", nargs="+", required=True)
    ap.add_argument("--classes"); ap.add_argument("--fp32", action="store_true"); ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--weights-file")
    a = ap.parse_args()
    model = vi.load_model(a.model)
    crop = model["input"]["shape"][1]; xs = model["input"]["x_scale"]
    classes = load_classes(a.classes or os.path.join(a.model, "classes.txt"))
    if a.fp32:
        import torch
        from PIL import Image
        from torchvision.models import vgg16, VGG16_Weights
        wenum = VGG16_Weights.IMAGENET1K_V1
        net = vgg16(weights=None) if a.weights_file else vgg16(weights=wenum)
        if a.weights_file: net.load_state_dict(torch.load(a.weights_file, map_location="cpu"))
        net.eval()
    for path in a.image:
        name = os.path.splitext(os.path.basename(path))[0]
        x = preprocess(path, crop)
        x_q = quantize_input(x, xs)
        print(f"\n{path}")
        logits, acc, acts = vi.forward_int(model, x_q)
        print("  integer model (= what the NMC must produce):"); print_top5(logits, classes, "    ")
        if a.fp32:
            tv = wenum.transforms()(Image.open(path).convert("RGB")).numpy()
            print(f"  preprocessing vs torchvision: max abs diff {np.abs(tv - x).max():.2e}")
            with torch.no_grad(): f = net(torch.from_numpy(tv).unsqueeze(0))[0].numpy()
            print("  FP32 torch:"); print_top5(f, classes, "    ")
        if a.save_ref:
            np.save(os.path.join(a.model, f"input_q_{name}.npy"), x_q)
            np.savez(os.path.join(a.model, f"ref_{name}.npz"), logits=logits, acc=acc, **{f"act{i}": t for i, t in enumerate(acts)})
            print(f"  saved input_q_{name}.npy and ref_{name}.npz in {a.model}")

if __name__ == "__main__":
    main()