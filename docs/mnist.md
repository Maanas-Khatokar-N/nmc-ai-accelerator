# MNIST CNN on the NMC accelerator (PYNQ-Z2)

A small handwritten-digit CNN running on the same bitstream as VGG-16. The two conv layers (with ReLU and max-pool) run on the 4 NMC banks, and the two FC layers run on the ARM. **No RTL change and no Vivado rebuild are needed**: the board flow is driven by a model package (`manifest.json` + `.npy` files), so MNIST is a new package plus a runner.

## 1. Why this model fits the hardware

The NMC cluster runs **3 × 3, stride-1, pad-1 convolutions** (INT8 × INT8 → INT32), and the post-proc unit runs **2 × 2 max-pool → requant → ReLU** in place. Anything else (FC layers, softmax) runs on the ARM. The network uses only those operations:

| Layer | Operation | Output | Runs on | MACs |
|---|---|---|---|---|
| input | 28 × 28 grey, normalised, INT8 | 1 × 28 × 28 | ARM | |
| conv1 | 3 × 3, 1 → 16, ReLU, pool 2 | 16 × 14 × 14 | NMC (4 banks) | 112,896 |
| conv2 | 3 × 3, 16 → 32, ReLU, pool 2 | 32 × 7 × 7 | NMC (4 banks) | 903,168 |
| fc1 | 1568 → 64, ReLU | 64 | ARM | 100,352 |
| fc2 | 64 → 10 (logits) | 10 | ARM | 640 |
| **total** | | | | **1.12 M** (91 % on the NMC) |

About 106 k parameters. For comparison, VGG-16 is 15.5 G MACs, so this model is about 14,000× smaller.

**Tiling for the 4 banks** (`fpga/board/models/mnist/tilings.json`, chosen by `train_mnist.py`):

| Layer | Plan | Rounds × passes | Compute (estimate) |
|---|---|---|---|
| conv1 | *spatial*: 2 × 2 tiles of 14 × 14 outputs, one per bank, all 16 kernels | 1 × 1 | 2,304 cycles |
| conv2 | *kernel*: the whole 14 × 14 map in every bank, 8 output channels per bank | 1 × 3 (Cin 16 > 7 per RF pass) | 18,432 cycles |

The tiles have to be pool-aligned (even sizes) because the on-chip post-proc pools each tile on its own. That is why conv2 splits by kernels: 14 / 2 = 7 would give odd tiles. In total that is **20,736 NMC cycles = 0.29 ms at 71.43 MHz**, so on the board the per-image time is set by the ARM-side Python (descriptor writes, DMA starts, FC), not by the accelerator.

## 2. Results (verified off-board)

| Check | Result |
|---|---|
| Float model, 10,000 MNIST test images | 99.01 % |
| INT8 integer model (= what the NMC computes), 10,000 test images | **99.03 %** |
| Host flow on the functional cluster model (`run_mnist.py --sim --test 1000`) | 99.10 %, 1000 / 1000 predictions identical to the INT8 model |
| RTL, random data with the MNIST layer shapes and tilings (`tiled_layer_golden.py`, host noise on) | conv1 and conv2 bit-exact |
| RTL, a real digit through both conv layers (`run_mnist_rtl.py`) | bit-exact, test image 0 → 7 (correct) |
| 10 sample "ink on paper" photos (`fpga/board/samples/`) | 10 / 10 correct |

On-board latency and throughput still have to be measured (step 5).

## 3. Step by step

### Step 1: train and export (PC, about 2 minutes, NumPy only)

The package is already committed in `fpga/board/models/mnist/`, so this step is only needed to retrain or change the network.

```bash
python3 fpga/scripts/train_mnist.py                  # downloads MNIST into sim/mnist/, 4 epochs, exports
python3 fpga/scripts/train_mnist.py --epochs 6       # longer
python3 fpga/scripts/train_mnist.py --from-float fpga/board/models/mnist/float_weights.npz   # re-quantise only
```

What it does:

1. Trains the float CNN (Adam, batch 64, the learning rate halves every epoch).
2. Quantises it with the **same** `quantize_model.py` used for VGG-16: per-output-channel symmetric INT8 weights, per-tensor INT8 activations (500 training images for calibration), INT32 bias, and a per-channel `(mult, shift)` requant.
3. Measures the INT8 accuracy with `int_model.forward_int`. This model is bit-exact with the hardware, so it is the accuracy the board will get.
4. Searches the tilings for 4 banks (pool-aligned; each extra round or pass costs host time).
5. Writes the package, `test_subset.npz` (first 1000 test images, already quantised, with labels and the INT8 model's predictions), `input_q.npy` + `ref.npz` (per-layer reference for test image 0), and `accuracy.json`.

> If you change the network, keep to these rules: 3 × 3 conv, pad 1, stride 1; pool 1 or 2; ReLU or no activation; every conv before every FC; and spatial sizes the tiler can split into pool-aligned tiles.

### Step 2: check on the PC (no board)

```bash
cd fpga/board
python3 run_mnist.py --sim --ref models/mnist/ref.npz --show   # one image, per-layer bit-exact check
python3 run_mnist.py --sim --test 1000                         # accuracy over the subset
python3 run_mnist.py --sim --image samples/digit_3.png --show  # a photo of a digit
cd ../..
python3 scripts/run_mnist_rtl.py --index 0                     # real digit through the RTL (iverilog, ~1 min)
```

`--sim` replaces the board with `SimBoard`, a functional model of the cluster behind the same register map, so the whole host flow (tiling, DMA layout, descriptors, post-proc, drain) is tested. Its timings are PC timings and are not board numbers.

### Step 3: copy to the board

The bitstream is unchanged. Copy only the new files into the folder on the board that already holds `nmc.bit`, `nmc.hwh` and `nmc_driver.py`:

```bash
scp fpga/board/run_mnist.py fpga/board/preprocess_mnist.py xilinx@<board-ip>:~/nmc/
scp -r fpga/board/models/mnist xilinx@<board-ip>:~/nmc/models/
scp -r fpga/board/samples xilinx@<board-ip>:~/nmc/
```

(`~/nmc` stands for your board folder.) Alternatively, copy the whole `fpga/board/` folder again. Either way, `run_mnist.py`, `models/mnist/` and `samples/` must end up next to `nmc_driver.py`.

### Step 4: bring-up and bit-exact check (board)

```bash
sudo -E python3 board_selftest.py --bit nmc.bit                              # as for VGG-16
sudo -E python3 run_mnist.py --bit nmc.bit --mhz 71.43 --ref models/mnist/ref.npz --show
```

Expected output: `conv1 OK`, `conv2 OK`, `fc1 OK`, `logits identical to the integer reference: True`, `prediction: 7`, `RUN PASSED`.

### Step 5: accuracy and speed (board)

```bash
sudo -E python3 run_mnist.py --bit nmc.bit --mhz 71.43 --test 1000 --json mnist_board.json
```

This prints the accuracy (it should be **99.10 %** on these 1000 images), whether all 1000 predictions equal the INT8 model (`bit-exact`), the per-image latency (mean, median and min, input tensor → logits), the throughput in images/s, and the NMC cycles per image (expect 20,736). The first image is a warm-up that is not timed, because the DMA buffers are allocated on first use.

Record these numbers for the report. The latency here is mostly Python on the 650 MHz Cortex-A9, not the accelerator.

### Step 6: your own handwriting (board)

```bash
sudo -E python3 run_mnist.py --bit nmc.bit --mhz 71.43 --image samples/digit_*.png
sudo -E python3 run_mnist.py --bit nmc.bit --mhz 71.43 --image my_seven.jpg --show
```

Write one digit with a thick dark marker on plain white paper, photograph it straight on, and crop it roughly. `preprocess_mnist.py` then inverts it, removes the background, scales the digit to 20 × 20, and centres it by its centre of mass in a 28 × 28 frame, as the MNIST digits were made. `--show` prints what the network actually sees, which is the first thing to look at if a prediction is wrong. Thin pen strokes, digits touching the edge, or several digits in one photo are the usual causes of errors.

## 4. Making it faster (next steps)

The accelerator itself needs about 0.29 ms per image. To get closer to that:

- **4 images per round**: give each bank a whole image (conv1 + conv2 of one image per bank) instead of splitting one image over 4 banks. That cuts the per-image host work by about 4×.
- **Resident weights**: the conv weights (4.8 k words) fit in every bank. Load them once instead of once per image, and only DMA the 28 × 28 input.
- **Pre-built descriptors**: the register values are the same for every image, so write them once and only press `CONV_START` / `PP_START` per step.
- **FC on the NMC**: an FC layer is a 1 × 1 conv over a 1 × 1 map. It would run at low PE utilisation, but the ARM work would be gone.

## 5. Files

| File | Purpose |
|---|---|
| `fpga/scripts/train_mnist.py` | train (NumPy), quantise, choose tilings, export the package |
| `fpga/board/run_mnist.py` | board / `--sim` runner: `--ref`, `--test N`, `--image` |
| `fpga/board/preprocess_mnist.py` | photo of a digit → MNIST-style 28 × 28 INT8 input |
| `fpga/board/models/mnist/` | the INT8 model package, tilings, test subset, reference |
| `fpga/board/samples/digit_0..9.png` | sample digit photos for the demo |
| `scripts/run_mnist_rtl.py` | a real digit through the RTL conv layers (iverilog) |
