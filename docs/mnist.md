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

**Tiling for the 4 banks** (`fpga/board/mnist/model/tilings.json`, chosen by `train_mnist.py`):

| Layer | Plan | Rounds × passes | Compute (estimate) |
|---|---|---|---|
| conv1 | *spatial*: 2 × 2 tiles of 14 × 14 outputs, one per bank, all 16 kernels | 1 × 1 | 2,304 cycles |
| conv2 | *kernel*: the whole 14 × 14 map in every bank, 8 output channels per bank | 1 × 3 (Cin 16 > 7 per RF pass) | 18,432 cycles |

The tiles have to be pool-aligned (even sizes) because the on-chip post-proc pools each tile on its own. That is why conv2 splits by kernels: 14 / 2 = 7 would give odd tiles. The MAC work alone is 20,736 cycles. On the board the NMC counters measure **34,808 cycles = 0.49 ms at 71.43 MHz**, because register-file loads and stalls count too. Either way, the per-image time on the board is set by the ARM-side Python (descriptor writes, DMA starts, FC), not by the accelerator.

## 2. Results

### On the PYNQ-Z2 (4 banks, 71.43 MHz)

| | |
|---|---|
| Accuracy, first 1000 MNIST test images (`--test 1000`) | **99.10 %** (991 / 1000) |
| Same predictions as the INT8 model | **1000 / 1000**, bit-exact |
| Latency per image, input tensor → logits | **30.1 ms** mean (median 30.07 ms, min 29.45 ms) |
| Throughput | **33 images/s** |
| NMC compute per image | 34,808 cycles = 0.49 ms |
| Per-layer `--ref` check | conv1, conv2, fc1 OK; logits identical to the integer reference |
| Sample photos `mnist/samples/digit_0..9.png` | 10 / 10 correct |

Breakdown for one image (`--image`): DMA load 2.3 ms, accelerator run 3.8 ms, post-proc 4.8 ms, drain 4.3 ms, FC 3.5 ms. The rest of the ~33 ms is Python on the ARM. The first image after start-up takes 64–75 ms because it allocates the DMA buffers.

### Off-board

| Check | Result |
|---|---|
| Float model, 10,000 MNIST test images | 99.01 % |
| INT8 integer model (= what the NMC computes), 10,000 test images | **99.03 %** |
| Host flow on the functional cluster model (`run_mnist.py --sim --test 1000`) | 99.10 %, 1000 / 1000 predictions identical to the INT8 model |
| RTL, random data with the MNIST layer shapes and tilings (`tiled_layer_golden.py`, host noise on) | conv1 and conv2 bit-exact |
| RTL, a real digit through both conv layers (`run_mnist_rtl.py`) | bit-exact, test image 0 → 7 (correct) |
| 10 sample "ink on paper" photos (`fpga/board/mnist/samples/`) | 10 / 10 correct |

## 3. Step by step

### Step 1: train and export (PC, about 2 minutes, NumPy only)

The package is already committed in `fpga/board/mnist/model/`, so this step is only needed to retrain or change the network.

```bash
python3 fpga/scripts/train_mnist.py                  # downloads MNIST into sim/mnist/, 4 epochs, exports
python3 fpga/scripts/train_mnist.py --epochs 6       # longer
python3 fpga/scripts/train_mnist.py --from-float fpga/board/mnist/model/float_weights.npz   # re-quantise only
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
python3 mnist/run_mnist.py --sim --ref mnist/model/ref.npz --show         # one image, per-layer bit-exact check
python3 mnist/run_mnist.py --sim --test 1000                              # accuracy over the subset
python3 mnist/run_mnist.py --sim --image mnist/samples/digit_3.png --show # a photo of a digit
cd ../..
python3 scripts/run_mnist_rtl.py --index 0                     # real digit through the RTL (iverilog, ~1 min)
```

`--sim` replaces the board with `SimBoard`, a functional model of the cluster behind the same register map, so the whole host flow (tiling, DMA layout, descriptors, post-proc, drain) is tested. Its timings are PC timings and are not board numbers.

### Step 3: copy to the board

The bitstream is unchanged. Copy the whole `fpga/board/` folder to the board, or at least `driver/`, `mnist/` and `board_selftest.py`. All the commands below run from that folder (the one with `nmc.bit`). Moving an existing board folder from the old flat layout is described in [`vgg16.md`](vgg16.md#step-3-copy-to-the-board).

### Step 4: bring-up and bit-exact check (board)

```bash
sudo -E python3 board_selftest.py --bit nmc.bit
sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --ref mnist/model/ref.npz --show
```

Expected output: `conv1 OK`, `conv2 OK`, `fc1 OK`, `logits identical to the integer reference: True`, `prediction: 7`, `RUN PASSED`.

### Step 5: accuracy and speed (board)

```bash
sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --test 1000 --json mnist_board.json
```

This prints the accuracy, whether all predictions equal the INT8 model (`bit-exact`), the per-image latency (mean, median and min), the throughput and the NMC cycles per image. The first image is a warm-up that is not timed. The measured numbers are in section 2.

### Step 6: your own handwriting (board)

```bash
sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --image mnist/samples/digit_*.png
sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --image my_seven.jpg --show
```

Write one digit with a thick dark marker on plain white paper, photograph it straight on, and crop it roughly. `preprocess_mnist.py` then inverts it, removes the background, scales the digit to 20 × 20, and centres it by its centre of mass in a 28 × 28 frame, as the MNIST digits were made. `--show` prints what the network actually sees, which is the first thing to look at if a prediction is wrong. Thin pen strokes, digits touching the edge, or several digits in one photo are the usual causes of errors.

### Step 7: draw digits in the browser (board)

```bash
cd web && sudo python3 server.py
```

Open `http://<board-ip>:8080`, choose **MNIST digits**, then either **Draw** a digit with the mouse or a finger or **Upload a photo**, and press **Recognise on accelerator**. Tick *Recognise when I stop drawing* to have it run by itself 0.8 s after the last stroke. The page shows the digit, all ten probabilities, the 28 × 28 image the network actually received, and the timings.

For MNIST the server keeps one `run_mnist.py --serve` process running. It loads the overlay, sets the clock, loads the model and allocates the DMA buffers once, and then answers each drawing in the per-image time above, instead of starting Python and reloading the bitstream for every digit. Running VGG-16 or *Re-initialise board* stops that process first, because they reprogram the FPGA, and it starts again with the next digit. Details: [`fpga/board/web/README.md`](../fpga/board/web/README.md).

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
| `fpga/board/mnist/run_mnist.py` | board / `--sim` runner: `--ref`, `--test N`, `--image`, `--serve` (web console worker) |
| `fpga/board/mnist/preprocess_mnist.py` | photo or drawing of a digit → MNIST-style 28 × 28 INT8 input |
| `fpga/board/mnist/model/` | the INT8 model package, tilings, test subset, reference |
| `fpga/board/mnist/samples/digit_0..9.png` | sample digit photos for the demo |
| `scripts/run_mnist_rtl.py` | a real digit through the RTL conv layers (iverilog) |
