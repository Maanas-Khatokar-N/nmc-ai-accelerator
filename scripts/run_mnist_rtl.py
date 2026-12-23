#!/usr/bin/env python3
"""
Run a real MNIST digit through the RTL: both conv layers of the MNIST model on the 4-bank NMC cluster
(iverilog, tb/integration/cluster_tb.v), with the same tilings the board uses (fpga/board/mnist/model/tilings.json).

    python3 scripts/run_mnist_rtl.py                 # test image 0
    python3 scripts/run_mnist_rtl.py --index 7 --noise

Per conv layer: real int8 activations + weights -> per-round/pass hex images -> cluster_tb -> INT32 OFMap
tiles read back from every bank -> compared bit-exactly with NumPy -> max-pool + requant + ReLU
(int_model, same arithmetic as rtl/postproc, which postproc_golden.py / cluster_pp_golden.py verify) ->
next layer. fc1/fc2 then run in NumPy as on the ARM, and the prediction is printed.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fpga", "board", "driver"))
import tiling_plan as tp
import int_model as vi
from tiled_layer_golden import build_program, check, DATA

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "fpga", "board", "mnist", "model"))
    ap.add_argument("--index", type=int, default=0, help="image of <model>/test_subset.npz")
    ap.add_argument("--noise", action="store_true", help="random host traffic on the bank ports")
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(DATA, exist_ok=True); os.makedirs("sim/build", exist_ok=True); os.makedirs("sim/waveform", exist_ok=True)
    vvp = "sim/build/cluster.vvp"
    r = subprocess.run(["iverilog", "-g2012", "-o", vvp, "tb/integration/cluster_tb.v"] +
                       sorted(glob.glob("rtl/**/*.v", recursive=True)), capture_output=True, text=True)
    if r.returncode: print(r.stderr); sys.exit(2)

    model = vi.load_model(a.model, mmap=False)
    til = json.load(open(os.path.join(a.model, "tilings.json")))["layers"]
    d = np.load(os.path.join(a.model, "test_subset.npz"))
    x, label = d["x"][a.index], int(d["y"][a.index])
    _, _, ref_acts = vi.forward_int(model, x)
    ok = True
    for li, L in enumerate(model["layers"]):
        if L["type"] != "conv": break
        cin, H, W = x.shape
        t = til[L["name"]]
        lay = tp.Layer(L["name"], H, W, cin, L["cout"], pad=L.get("pad", 1))
        plan = tp.build_plan(lay, tp.Tiling(t["n_if"], t["tc"], t["tk"]), t["policy"])
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        w = np.asarray(L["w"], dtype=np.int8)
        gold = vi.conv_acc(xp, w)
        for f in glob.glob(f"{DATA}/r*_b*.hex"): os.remove(f)
        rounds, npass, _ = build_program(plan, xp, w, 0)
        res = subprocess.run(["vvp", vvp, f"+NROUNDS={len(rounds)}", f"+NPASS={npass}", f"+NOISE={int(a.noise)}"],
                             capture_output=True, text=True)
        if "TIMEOUT" in res.stdout or "CLUSTER" not in res.stdout:
            print(f"FAIL {L['name']}: simulation problem\n{res.stdout[-400:]}"); sys.exit(1)
        tag = f"{L['name']} {cin}x{H}x{W}->{L['cout']} ({t['policy']}, n_if={t['n_if']} tk={t['tk']}, {npass} pass(es))"
        ok &= check(plan, rounds, npass, gold, tag)
        y = vi.requant(vi.maxpool(gold, L["pool"]) if L["pool"] > 1 else gold, L["bias"], L["mult"], L["shift"], L["relu"])
        x = y.astype(np.int8)
        same = np.array_equal(x, ref_acts[li]); ok &= same
        print(f"      after pool + requant + ReLU: {x.shape} {'matches' if same else 'DIFFERS FROM'} the integer model")
    for L in model["layers"][li:]:
        acc = vi.fc_acc(x, L["w"]) + np.asarray(L["bias"], dtype=np.int64)
        if L.get("final"): logits = acc * np.asarray(L["scale"]); break
        x = vi.requant(acc, np.zeros_like(acc), L["mult"], L["shift"], L["relu"]).astype(np.int8)
    print(f"\ntest image {a.index}: label {label}, prediction {int(np.argmax(logits))}")
    print("ALL PASSED" if ok else "FAILURES"); sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
