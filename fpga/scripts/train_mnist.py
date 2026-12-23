#!/usr/bin/env python3
"""
Train a small MNIST CNN that maps 1:1 onto the NMC cluster, quantise it to INT8 and export a model package
for the PYNQ-Z2 (numpy only, no torch).

Network (every conv layer is something the NMC + post-proc unit runs natively):

  input  1 x 28 x 28   (int8, symmetric)
  conv1  3x3, pad 1,  1 -> 16 ch, ReLU, max-pool 2   -> 16 x 14 x 14    NMC  (4 banks)
  conv2  3x3, pad 1, 16 -> 32 ch, ReLU, max-pool 2   -> 32 x 7 x 7      NMC  (4 banks)
  fc1    1568 -> 64, ReLU                                               ARM
  fc2    64 -> 10  (logits)                                             ARM

  ~1.12 M MACs per image (VGG-16: 15.5 G), ~106 k parameters.

Usage (from the repo root):
  python3 fpga/scripts/train_mnist.py                         # download MNIST, train 4 epochs, export
  python3 fpga/scripts/train_mnist.py --data ~/mnist --epochs 5
  python3 fpga/scripts/train_mnist.py --from-float fpga/board/mnist/model/float_weights.npz   # re-quantise only

Writes fpga/board/mnist/model/:
  manifest.json + L*_*.npy   integer model (same format as vgg16/model, see fpga/board/driver/int_model.py)
  tilings.json               per-layer tiling for the 4-bank cluster (pool-aligned for the on-chip post-proc)
  test_subset.npz            first --n-test test images, already quantised (int8) + labels, for on-board accuracy runs
  input_q.npy, ref.npz       one test image and its per-layer integer reference (run_mnist.py --ref)
  classes.txt                0 .. 9
  float_weights.npz          trained float weights (re-quantise without retraining)
"""
import argparse, gzip, json, os, sys, time, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.join(HERE, "..", "board")
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(BOARD, "driver"))
import int_model as vi
import tiling_plan as tp
from quantize_model import quantize_model

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
FILES = dict(xtr="train-images-idx3-ubyte", ytr="train-labels-idx1-ubyte",
             xte="t10k-images-idx3-ubyte", yte="t10k-labels-idx1-ubyte")
MIRROR = "https://raw.githubusercontent.com/fgnt/mnist/master/"      # same files as yann.lecun.com
ARCH = [dict(type="conv", name="conv1", cin=1, cout=16, pool=2),
        dict(type="conv", name="conv2", cin=16, cout=32, pool=2),
        dict(type="fc", name="fc1", nin=32 * 7 * 7, nout=64, relu=True),
        dict(type="fc", name="fc2", nin=64, nout=10, relu=False, final=True)]

# ----------------------------------------------------------------------------- data
def _read_idx(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as f: raw = f.read()
    nd = raw[3]; dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * nd).reshape(dims)

def load_mnist(d):
    os.makedirs(d, exist_ok=True); out = {}
    for k, f in FILES.items():
        p = next((os.path.join(d, n) for n in (f, f + ".gz") if os.path.exists(os.path.join(d, n))), None)
        if p is None:
            p = os.path.join(d, f + ".gz"); print(f"downloading {f}.gz ...")
            urllib.request.urlretrieve(MIRROR + f + ".gz", p)
        out[k] = _read_idx(p)
    return out

def normalise(u8):                         # uint8 [N,28,28] -> float32 [N,1,28,28]
    return ((u8.astype(np.float32) / 255.0 - MNIST_MEAN) / MNIST_STD)[:, None]

# ----------------------------------------------------------------------------- float layers (batched, im2col)
def im2col(xp, k=3):                       # xp [B,C,H+2,W+2] -> [B*H*W, C*k*k]  (column order c,kr,kc = weight order)
    B, C, Hp, Wp = xp.shape; H, W = Hp - k + 1, Wp - k + 1
    cols = np.empty((B, H, W, C, k, k), dtype=xp.dtype)
    for i in range(k):
        for j in range(k):
            cols[:, :, :, :, i, j] = xp[:, :, i:i + H, j:j + W].transpose(0, 2, 3, 1)
    return cols.reshape(B * H * W, C * k * k)

def col2im(dcols, shape, k=3):
    B, C, H, W = shape
    d = dcols.reshape(B, H, W, C, k, k); dxp = np.zeros((B, C, H + 2, W + 2), dtype=dcols.dtype)
    for i in range(k):
        for j in range(k):
            dxp[:, :, i:i + H, j:j + W] += d[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, 1:-1, 1:-1]

def init_params(rng):
    P = {}
    for L in ARCH:
        fan_in = L["cin"] * 9 if L["type"] == "conv" else L["nin"]
        shape = (L["cout"], L["cin"], 3, 3) if L["type"] == "conv" else (L["nout"], L["nin"])
        P[L["name"] + "_w"] = (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)
        P[L["name"] + "_b"] = np.zeros(shape[0], dtype=np.float32)
    return P

def forward(P, x, train=False):
    cache = []
    for L in ARCH:
        w, b = P[L["name"] + "_w"], P[L["name"] + "_b"]
        if L["type"] == "conv":
            B, C, H, W = x.shape
            cols = im2col(np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))))
            y = (cols @ w.reshape(w.shape[0], -1).T + b).reshape(B, H, W, -1).transpose(0, 3, 1, 2)
            r = np.maximum(y, 0)
            p = r.reshape(B, -1, H // 2, 2, W // 2, 2).max(axis=(3, 5))
            if train: cache.append((cols, x.shape, y, r, p))
            x = p
        else:
            xin = x.reshape(x.shape[0], -1)
            y = xin @ w.T + b
            if train: cache.append((xin, x.shape, y))
            x = np.maximum(y, 0) if L["relu"] else y
    return x, cache

def backward(P, cache, dlogits):
    G = {}; d = dlogits
    for L, c in zip(reversed(ARCH), reversed(cache)):
        w = P[L["name"] + "_w"]
        if L["type"] == "fc":
            xin, xshape, y = c
            if L["relu"]: d = d * (y > 0)
            G[L["name"] + "_w"] = d.T @ xin; G[L["name"] + "_b"] = d.sum(0)
            d = (d @ w).reshape(xshape)
        else:
            cols, xshape, y, r, p = c
            B, Co, H, W = y.shape
            up = np.repeat(np.repeat(p, 2, axis=2), 2, axis=3)
            mask = (r == up) & (r > 0)                    # max-pool + ReLU gradient
            dy = mask * np.repeat(np.repeat(d, 2, axis=2), 2, axis=3)
            dyf = dy.transpose(0, 2, 3, 1).reshape(-1, Co)
            G[L["name"] + "_w"] = (dyf.T @ cols).reshape(w.shape); G[L["name"] + "_b"] = dyf.sum(0)
            if L is not ARCH[0]: d = col2im(dyf @ w.reshape(Co, -1), xshape)
    return G

def train(data, epochs, bs, lr, seed, log=print):
    rng = np.random.default_rng(seed)
    P = init_params(rng); M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
    X, Y = normalise(data["xtr"]), data["ytr"].astype(np.int64)
    t, n = 0, X.shape[0]
    for ep in range(epochs):
        perm = rng.permutation(n); t0 = time.time(); loss_sum = correct = 0
        a = lr * (0.5 ** ep)                               # halve the learning rate every epoch
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; x, y = X[idx], Y[idx]
            logits, cache = forward(P, x, train=True)
            z = logits - logits.max(1, keepdims=True); e = np.exp(z); pr = e / e.sum(1, keepdims=True)
            loss_sum += -np.log(pr[np.arange(len(y)), y] + 1e-12).sum(); correct += (logits.argmax(1) == y).sum()
            pr[np.arange(len(y)), y] -= 1.0
            G = backward(P, cache, (pr / len(y)).astype(np.float32))
            t += 1
            for k in P:                                    # Adam
                M[k] = 0.9 * M[k] + 0.1 * G[k]; V[k] = 0.999 * V[k] + 0.001 * G[k] ** 2
                P[k] -= (a * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
        log(f"epoch {ep + 1}/{epochs}: loss {loss_sum / n:.4f}  train acc {100 * correct / n:.2f} %  "
            f"test acc (float) {100 * accuracy_float(P, data):.2f} %  ({time.time() - t0:.0f} s)")
    return P

def accuracy_float(P, data, bs=1000):
    X, Y = normalise(data["xte"]), data["yte"]
    return np.mean(np.concatenate([forward(P, X[i:i + bs])[0].argmax(1) for i in range(0, len(X), bs)]) == Y)

# ----------------------------------------------------------------------------- integer model, tiling, export
def float_layers(P):
    out = []
    for L in ARCH:
        d = dict(type=L["type"], name=L["name"], w=P[L["name"] + "_w"], b=P[L["name"] + "_b"],
                 relu=L.get("relu", True))
        if L["type"] == "conv": d["pool"] = L["pool"]
        if L.get("final"): d["final"] = True
        out.append(d)
    return out

def accuracy_int(model, xq, y):
    pred = np.array([int(np.argmax(vi.forward_int(model, x, collect=False)[0])) for x in xq])
    return np.mean(pred == y), pred

def plan_tilings(model, H, W, nb=4, step_cost=2000):
    """best (n_if, tc, tk, policy) per conv layer. The on-chip post-proc needs pool-aligned tiles. For a network
    this small the host overhead per step (descriptor writes, DMA starts, wait) dominates, so every
    (round x pass) step costs step_cost cycles on top of compute + host traffic."""
    til = {}
    for L in model["layers"]:
        if L["type"] != "conv": continue
        lay = tp.Layer(L["name"], H, W, L["cin"], L["cout"]); best = None
        for n_if in (1, 2, 3, 4, 7):
            for tc in (1, 2, 4):
                for tk in (1, 2, 4, 8, 16):
                    if tc > L["cin"] or tk > L["cout"]: continue
                    for pol in ("spatial", "kernel"):
                        try: p = tp.build_plan(lay, tp.Tiling(n_if, tc, tk), pol, nb=nb, pp_pool=L["pool"])
                        except ValueError: continue
                        s = p.stats; c = s["est_cycles"] + s["traffic"] + step_cost * s["rounds"] * s["passes"]
                        if best is None or c < best[0]: best = (c, n_if, tc, tk, pol, s)
        _, n_if, tc, tk, pol, s = best
        til[L["name"]] = dict(n_if=n_if, tc=tc, tk=tk, policy=pol, est_cycles=int(s["est_cycles"]),
                              host_words=int(s["traffic"]), rounds=s["rounds"], passes=s["passes"])
        H //= L["pool"]; W //= L["pool"]
    return dict(banks=nb, layers=til)

def main():
    ap = argparse.ArgumentParser(description="train + quantise + export the MNIST CNN for the NMC cluster")
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "sim", "mnist"), help="MNIST idx files (downloaded if missing)")
    ap.add_argument("--out", default=os.path.join(BOARD, "mnist", "model"))
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-calib", type=int, default=500); ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--banks", type=int, default=4)
    ap.add_argument("--from-float", help="skip training: re-quantise these float weights (.npz)")
    a = ap.parse_args()

    data = load_mnist(a.data)
    if a.from_float:
        P = dict(np.load(a.from_float)); print(f"float weights from {a.from_float}")
    else:
        print(f"training on {len(data['xtr'])} images, {a.epochs} epochs, batch {a.bs}")
        P = train(data, a.epochs, a.bs, a.lr, a.seed)
    print(f"float model: test accuracy {100 * accuracy_float(P, data):.2f} %")

    # ---- post-training quantisation (same code path as VGG-16)
    rng = np.random.default_rng(1)
    calib = list(normalise(data["xtr"][rng.choice(len(data["xtr"]), a.n_calib, replace=False)]).astype(np.float64))
    model, x_scale = quantize_model(float_layers(P), calib)
    model["input"].update(dataset="mnist", mean=MNIST_MEAN, std=MNIST_STD)
    xq_all = np.clip(np.rint(normalise(data["xte"]) / x_scale), -127, 127).astype(np.int8)
    t0 = time.time()
    acc_i, pred = accuracy_int(model, xq_all, data["yte"])
    print(f"INT8 model (bit-exact with the NMC): test accuracy {100 * acc_i:.2f} % on {len(xq_all)} images "
          f"({time.time() - t0:.0f} s)")

    # ---- export
    os.makedirs(a.out, exist_ok=True)
    vi.save_model(a.out, model)
    til = plan_tilings(model, 28, 28, nb=a.banks)
    json.dump(til, open(os.path.join(a.out, "tilings.json"), "w"), indent=1)
    n = a.n_test
    np.savez_compressed(os.path.join(a.out, "test_subset.npz"), x=xq_all[:n], y=data["yte"][:n].astype(np.uint8),
                        pred_int=pred[:n].astype(np.uint8))
    np.save(os.path.join(a.out, "input_q.npy"), xq_all[0])
    logits, acc, acts = vi.forward_int(model, xq_all[0])
    np.savez(os.path.join(a.out, "ref.npz"), logits=logits, acc=acc, **{f"act{i}": t for i, t in enumerate(acts)})
    open(os.path.join(a.out, "classes.txt"), "w").write("".join(f"{d}\n" for d in range(10)))
    np.savez(os.path.join(a.out, "float_weights.npz"), **P)
    json.dump(dict(float_acc=float(accuracy_float(P, data)), int8_acc=float(acc_i), n_test_images=int(len(xq_all)),
                   int8_acc_subset=float(np.mean(pred[:n] == data["yte"][:n])), n_subset=n,
                   macs_per_image=int(sum(L["cin"] * L["cout"] * 9 * h * h for L, h in
                                          zip([l for l in model["layers"] if l["type"] == "conv"], (28, 14)))
                                      + sum(l["nin"] * l["nout"] for l in model["layers"] if l["type"] == "fc"))),
              open(os.path.join(a.out, "accuracy.json"), "w"), indent=1)
    print(f"model package written to {os.path.normpath(a.out)}")
    for k, v in til["layers"].items():
        print(f"  {k}: n_if={v['n_if']} tc={v['tc']} tk={v['tk']} {v['policy']:7}  rounds={v['rounds']} "
              f"passes={v['passes']}  est {v['est_cycles']} NMC cycles")

if __name__ == "__main__":
    main()
