#!/usr/bin/env python3
"""
MNIST CNN on the PYNQ-Z2 NMC cluster: conv1/conv2 (+ ReLU + max-pool) on the 4 NMC banks, fc1/fc2 on the ARM.
Same bitstream, driver and model-package format as run_vgg16.py; the model comes from fpga/scripts/train_mnist.py.

On the board (as root), from the folder that holds nmc.bit:

  sudo -E python3 run_mnist.py --bit nmc.bit --mhz 71.43 --ref models/mnist/ref.npz      # bit-exact check, 1 image
  sudo -E python3 run_mnist.py --bit nmc.bit --mhz 71.43 --test 1000                     # accuracy + latency on 1000 test images
  sudo -E python3 run_mnist.py --bit nmc.bit --mhz 71.43 --image seven.png three.jpg      # your own digit images

  no hardware at all:  python3 run_mnist.py --sim --test 200     (functional model of the cluster)
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nmc_driver as nf
import int_model as vi

def open_board(a):
    """HwBoard (overlay + FCLK0 + CDMA) or SimBoard; returns (board, MHz)"""
    if a.sim:
        print("SIMULATION (functional model of the cluster, no hardware)")
        return nf.SimBoard(a.banks, a.bank_words), 71.43
    if not a.bit: sys.exit("--bit is required (or --sim)")
    from pynq import Overlay
    ol = Overlay(a.bit); mhz = 60.0
    try:
        from pynq import Clocks
        if a.mhz: Clocks.fclk0_mhz = a.mhz
        mhz = float(Clocks.fclk0_mhz); print(f"PL clock FCLK0 = {mhz:.2f} MHz")
    except Exception as e: print("(could not read/set FCLK0:", e, ")")
    cdma = a.cdma_base
    if not a.mmio and cdma is None:
        ips = [v for k, v in ol.ip_dict.items() if "cdma" in k.lower()]
        if not ips: sys.exit("no AXI CDMA in this overlay (use the DMA build, or --mmio)")
        cdma = ips[0]["phys_addr"]
    bd = nf.HwBoard(a.cfg_base, a.mem_base, a.banks, a.bank_words,
                    cdma_base=None if a.mmio else cdma, dma_mem_base=a.dma_mem_base)
    bd.cfg_w(nf.G["IRQEN"], 0)
    return bd, mhz

def softmax(z):
    z = np.asarray(z, dtype=np.float64); e = np.exp(z - z.max()); return e / e.sum()

def main():
    ap = argparse.ArgumentParser(description="MNIST CNN on the PYNQ-Z2 NMC cluster")
    ap.add_argument("--bit"); ap.add_argument("--sim", action="store_true"); ap.add_argument("--mmio", action="store_true")
    ap.add_argument("--model", default=os.path.join(HERE, "models", "mnist"))
    ap.add_argument("--image", nargs="+", help="image files with one handwritten digit each")
    ap.add_argument("--test", type=int, metavar="N", help="run the first N images of <model>/test_subset.npz")
    ap.add_argument("--start", type=int, default=0, help="first test image for --test")
    ap.add_argument("--input", help="quantised int8 input [1,28,28] .npy (default <model>/input_q.npy)")
    ap.add_argument("--ref", help="integer reference npz -> per-layer bit-exact check (single input)")
    ap.add_argument("--show", action="store_true", help="print each input digit as text")
    ap.add_argument("--cfg-base", type=lambda x: int(x, 0), default=0x40000000)
    ap.add_argument("--mem-base", type=lambda x: int(x, 0), default=0x40080000)
    ap.add_argument("--cdma-base", type=lambda x: int(x, 0)); ap.add_argument("--dma-mem-base", type=lambda x: int(x, 0))
    ap.add_argument("--banks", type=int, default=4); ap.add_argument("--bank-words", type=int, default=32768)
    ap.add_argument("--mhz", type=float, help="set FCLK0 (MHz); 71.43 is what the current build closes timing at")
    ap.add_argument("--pp-banks", type=lambda x: int(x, 0), help="banks with a post-proc unit (default: detected)")
    ap.add_argument("--host-pp", action="store_true", help="requant/ReLU/pool on the ARM instead of on chip")
    ap.add_argument("--json", help="write results (prediction or accuracy + timings) to this file")
    a = ap.parse_args()

    quiet = lambda *x, **k: None
    model = nf.FastModel(a.model)
    til_all = json.load(open(os.path.join(a.model, "tilings.json")))
    if til_all.get("banks", a.banks) != a.banks:
        print(f"warning: tilings.json was planned for {til_all['banks']} banks, running with --banks {a.banks}")
    til = til_all["layers"]
    bd, mhz = open_board(a)
    pp = None if a.host_pp else (a.pp_banks if a.pp_banks is not None else bd.probe_pp_banks())
    if not a.host_pp: print(f"post-proc on chip in banks 0x{pp:x}")
    xs = model.input["x_scale"]
    run = lambda x, **k: nf.run_network(bd, model, x, til, host_pp=a.host_pp, mhz=mhz, pp_banks=pp, **k)

    # ------------------------------------------------------------------ accuracy + latency over the test subset
    if a.test:
        d = np.load(os.path.join(a.model, "test_subset.npz"))
        X, Y, P_int = d["x"][a.start:a.start + a.test], d["y"][a.start:a.start + a.test], d["pred_int"][a.start:a.start + a.test]
        print(f"\nrunning {len(X)} test images (first one is a warm-up: buffers are allocated on first use)")
        run(X[0], log=quiet)
        times, cycles, preds = [], [], []
        t_all = time.perf_counter()
        for i, x in enumerate(X):
            logits, _, _, tot, wall = run(x, log=quiet)
            preds.append(int(np.argmax(logits))); times.append(wall); cycles.append(tot["crit"])
            if (i + 1) % 100 == 0 or i + 1 == len(X):
                print(f"  {i + 1:5d}/{len(X)}  accuracy so far {100 * np.mean(np.array(preds) == Y[:i + 1]):.2f} %")
        t_all = time.perf_counter() - t_all
        preds = np.array(preds); t = np.array(times) * 1e3; c = np.array(cycles)
        acc = float(np.mean(preds == Y)); same = int(np.sum(preds == P_int))
        print(f"\naccuracy            {100 * acc:.2f} %  ({int(np.sum(preds == Y))}/{len(Y)})")
        print(f"same as INT8 model  {same}/{len(Y)} predictions" + ("  (bit-exact)" if same == len(Y) else "  <-- MISMATCH"))
        print(f"latency per image   mean {t.mean():.2f} ms   median {np.median(t):.2f} ms   min {t.min():.2f} ms   "
              f"(input tensor -> logits)")
        print(f"throughput          {len(X) / t_all:.1f} images/s  ({t_all:.2f} s for {len(X)} images)")
        if c.any():
            print(f"NMC compute         {int(np.median(c))} cycles/image = {np.median(c) / (mhz * 1e3):.3f} ms at {mhz:.2f} MHz")
        if a.json:
            json.dump(dict(accuracy=acc, n=len(Y), bit_exact=same == len(Y), latency_ms_mean=float(t.mean()),
                           latency_ms_median=float(np.median(t)), images_per_s=len(X) / t_all,
                           nmc_cycles=int(np.median(c)), mhz=mhz), open(a.json, "w"), indent=1)
        sys.exit(0 if same == len(Y) else 1)

    # ------------------------------------------------------------------ single inputs (verbose per-layer log)
    inputs = []
    if a.image:
        from preprocess_mnist import to_mnist_u8, MEAN, STD
        mean, std = model.input.get("mean", MEAN), model.input.get("std", STD)
        for f in a.image:
            u8 = to_mnist_u8(f)
            x = np.clip(np.rint(((u8.astype(np.float32) / 255.0 - mean) / std)[None] / xs), -127, 127).astype(np.int8)
            inputs.append((os.path.basename(f), x, u8))
    else:
        f = a.input or os.path.join(a.model, "input_q.npy")
        x = np.load(f).astype(np.int8); inputs.append((os.path.basename(f), x, None))
    ref = np.load(a.ref) if a.ref else None
    ok_all, out = True, []
    for name, x, u8 in inputs:
        print(f"\n=== {name} ===")
        if a.show:
            from preprocess_mnist import ascii_digit
            img = u8 if u8 is not None else np.clip((x[0].astype(np.float32) * xs * 0.3081 + 0.1307) * 255, 0, 255).astype(np.uint8)
            print(ascii_digit(img))
        logits, acts, ok, tot, wall = run(x, ref=ref)
        ok_all &= ok
        p = softmax(logits); k = int(np.argmax(p))
        if ref is not None:
            same = np.allclose(logits, ref["logits"], rtol=0, atol=1e-9)
            print(f"logits identical to the integer reference: {same}"); ok_all &= bool(same)
        cpu = int(np.argmax(vi.forward_int(vi.load_model(a.model), x, collect=False)[0]))
        print(f"prediction: {k}  ({100 * p[k]:.1f} %)   runner-up: {int(np.argsort(-p)[1])} ({100 * np.sort(p)[-2]:.1f} %)"
              f"   [integer model on the ARM says {cpu}]")
        print("probabilities: " + "  ".join(f"{d}:{100 * p[d]:.0f}%" for d in range(10)))
        if tot["crit"]:
            print(f"NMC compute {tot['crit']} cycles = {tot['crit'] / (mhz * 1e3):.3f} ms at {mhz:.2f} MHz "
                  f"({tot['macs']} MACs on the NMC)")
        print(f"inference time (input tensor -> logits): {wall * 1e3:.2f} ms  "
              f"[load {tot['load'] * 1e3:.1f}  run {tot['run'] * 1e3:.1f}  post-proc {tot['pp'] * 1e3:.1f}  "
              f"drain {tot['drain'] * 1e3:.1f}  FC {tot['fc'] * 1e3:.1f} ms]")
        out.append(dict(file=name, digit=k, prob=round(100 * float(p[k]), 2), ms=round(wall * 1e3, 2)))
    if a.json: json.dump(out, open(a.json, "w"), indent=1)
    print("\nRUN PASSED" if ok_all else "\nRUN FAILED")
    sys.exit(0 if ok_all else 1)

if __name__ == "__main__":
    main()
