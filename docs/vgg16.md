# VGG-16 on the NMC accelerator (PYNQ-Z2)

The full VGG-16 ImageNet classifier on the PYNQ-Z2. The 13 conv layers (with ReLU and max-pool) run on the 4 NMC banks, and the three FC layers run on the ARM. The output is bit-exact with the integer reference model on every layer.

## 1. What runs where

| Part | Runs on | Notes |
|---|---|---|
| JPEG decode, resize 256, centre crop 224, normalise, INT8 | ARM | `vgg16/preprocess.py` matches torchvision's VGG-16 preprocessing |
| conv1_1 … conv5_3 (3 × 3, pad 1, stride 1) | NMC, 4 banks | INT8 × INT8 → INT32 in the PEs |
| ReLU, 2 × 2 max-pool, requant to INT8 | NMC post-proc unit | in place, in every bank (PP_BANKS = 0xf) |
| fc6 (25088 → 4096), fc7 (4096 → 4096), fc8 (4096 → 1000) | ARM | sparse-aware NumPy, transposed weights |
| softmax, top-5 | ARM | |

Work per image: 15.35 G MACs in the conv layers (99.2 %) and 0.12 G in the FC layers.

### Tiling of the conv layers over the 4 banks

`vgg16/model/tilings.json`. *Spatial*: the banks take different image tiles. *Kernel*: the banks take different output channels. `n_if` splits the image, `tc` the input channels (passes) and `tk` the output channels.

| Layer | Channels | Output | Pool | Policy | n_if | tc | tk | MACs |
|---|---|---|---|---|---|---|---|---|
| conv1_1 | 3 → 64 | 224 × 224 | – | spatial | 4 | 1 | 16 | 0.09 G |
| conv1_2 | 64 → 64 | 224 × 224 | 2 × 2 | spatial | 8 | 4 | 2 | 1.85 G |
| conv2_1 | 64 → 128 | 112 × 112 | – | spatial | 4 | 4 | 4 | 0.92 G |
| conv2_2 | 128 → 128 | 112 × 112 | 2 × 2 | spatial | 4 | 8 | 4 | 1.85 G |
| conv3_1 | 128 → 256 | 56 × 56 | – | spatial | 2 | 8 | 8 | 0.92 G |
| conv3_2 | 256 → 256 | 56 × 56 | – | spatial | 2 | 16 | 8 | 1.85 G |
| conv3_3 | 256 → 256 | 56 × 56 | 2 × 2 | spatial | 2 | 16 | 8 | 1.85 G |
| conv4_1 | 256 → 512 | 28 × 28 | – | kernel | 1 | 16 | 16 | 0.92 G |
| conv4_2 | 512 → 512 | 28 × 28 | – | kernel | 1 | 32 | 16 | 1.85 G |
| conv4_3 | 512 → 512 | 28 × 28 | 2 × 2 | kernel | 1 | 32 | 16 | 1.85 G |
| conv5_1 | 512 → 512 | 14 × 14 | – | kernel | 1 | 64 | 4 | 0.46 G |
| conv5_2 | 512 → 512 | 14 × 14 | – | kernel | 1 | 64 | 4 | 0.46 G |
| conv5_3 | 512 → 512 | 14 × 14 | 2 × 2 | kernel | 1 | 64 | 4 | 0.46 G |

## 2. Results (PYNQ-Z2, 4 banks, 71.43 MHz)

| | |
|---|---|
| Time per image | **11.05 s** input tensor → logits (11.18 s including JPEG decode / resize) |
| NMC compute | 387,958,208 cycles = 5.43 s → **5.65 GOPS** compute-only (peak 9.14 GOPS) |
| Data movement | 90.8 M words over the AXI CDMA |
| Correctness | bit-exact with the integer reference on every layer (`--ref`) |
| Example | ant image → top-1 *ant* (98.8 %) |

Where the time goes: load + descriptors 2.05 s, conv run 6.14 s, post-proc 0.43 s, drain 0.47 s, FC on the ARM 1.25 s. The ARM prepares the next tiles (3.82 s) while the accelerator runs.

## 3. Step by step

### Step 1: the model package

`fpga/board/vgg16/model/` (~150 MB, in the repository) holds the quantised network in the same format as every model here (`driver/int_model.py`):

| File | Contents |
|---|---|
| `manifest.json` | layer list, shapes, input scale |
| `L<nn>_<layer>_w.npy` | INT8 weights (per-output-channel symmetric) |
| `…_bias.npy`, `…_mult.npy`, `…_shift.npy` | INT32 bias and per-channel requant `(mult, shift)` |
| `L15_fc8_scale.npy` | logit scale of the last layer |
| `tilings.json` | tiling per conv layer (table above) |
| `classes.txt` | the 1000 ImageNet class names |
| `input_q.npy` + `ref.npz`, `input_q_elephant.npy` + `ref_elephant.npz` | quantised test inputs and their per-layer integer references |

The quantisation is `fpga/scripts/quantize_model.py`: per-channel INT8 weights, per-tensor INT8 activations, with bias and requant folded into the accumulator domain. The script that exported the torchvision VGG-16 weights into this package is not in the repository, so the committed package is the one to use.

On the first run on the board, the runner writes transposed FC weights (`L13_fc6_wT.npy` …, about 120 MB) next to the model, one time only. They are git-ignored.

### Step 2: check on the PC (no board)

```bash
# integer model on any image: what the board must reproduce
python3 fpga/scripts/classify_pc.py --model fpga/board/vgg16/model --image cat.jpg

# compare with FP32 torchvision and save a reference for that image (needs torch + torchvision)
python3 fpga/scripts/classify_pc.py --model fpga/board/vgg16/model --image cat.jpg --fp32 --save-ref

# whole host flow (tiling, DMA layout, descriptors, post-proc) against the functional cluster model,
# checked layer by layer (a few minutes)
python3 fpga/board/vgg16/run_vgg16.py --sim --ref fpga/board/vgg16/model/ref.npz

# CONV1-1 of a real image through the RTL (iverilog; needs torch + torchvision)
python3 scripts/run_vgg16_conv1_1.py --image cat.jpg
```

### Step 3: copy to the board

Copy the whole `fpga/board/` folder to the board, for example to `/home/xilinx/jupyter_notebooks/nmc_accelerator/`. Every command below is run from that folder.

> **If the board still has the old flat layout** (`run_vgg16.py` and `models/` next to `nmc.bit`), you don't need to copy the 150 MB model again. Move it instead:
> ```bash
> mkdir -p vgg16 mnist synth
> mv models/vgg16 vgg16/model && mv models/mnist mnist/model && mv models/synth synth/model && mv samples mnist/
> ```
> Then copy the new code folders (`driver/`, `vgg16/*.py`, `mnist/*.py`, `board_selftest.py`, `web/`) over, and delete the old `.py` files next to `nmc.bit`.

### Step 4: bring-up

```bash
sudo -E python3 board_selftest.py --bit nmc.bit
```

The self-test reads the build parameters (banks, post-proc banks, performance counters) from `nmc.hwh` and prints them on its first line. It should end with `ALL STAGES PASSED`.

### Step 5: bit-exact check

```bash
sudo -E python3 vgg16/run_vgg16.py --bit nmc.bit --mhz 71.43 --ref vgg16/model/ref.npz
sudo -E python3 vgg16/run_vgg16.py --bit nmc.bit --mhz 71.43 \
     --input vgg16/model/input_q_elephant.npy --ref vgg16/model/ref_elephant.npz
```

Every layer shows `OK`, the logits are identical to the reference, and the run ends with `NETWORK RUN PASSED`.

### Step 6: classify your own images

```bash
sudo -E python3 vgg16/run_vgg16.py --bit nmc.bit --mhz 71.43 --image ball.jpg
sudo -E python3 vgg16/run_vgg16.py --bit nmc.bit --mhz 71.43 --image a.jpg b.jpg c.jpg   # model loaded once
```

Use `--mhz 71.43`: it is the clock the current build closes timing at (`fpga/vivado/reports/summary.md`). The model and the classes file default to `vgg16/model/`.

Useful options:

| Option | Effect |
|---|---|
| `--json out.json` | top-5 and timings of the last image as JSON |
| `--host-pp` | requant / ReLU / pool on the ARM instead of on chip (slower, for comparison) |
| `--pp-banks 0x3` | use the on-chip post-proc only in these banks |
| `--mmio` | old bitstream without the AXI CDMA (ARM copies, much slower) |
| `--model synth/model` | the small synthetic network, for a quick end-to-end test |

### Step 7: in the browser

`web/server.py` serves a page where you pick **VGG-16** or **MNIST digits**, upload a photo and see the top-5, the timings and the per-layer table. See [`fpga/board/web/README.md`](../fpga/board/web/README.md).

## 4. Files

| File | Purpose |
|---|---|
| `fpga/board/vgg16/run_vgg16.py` | board / `--sim` runner: `--image`, `--ref`, `--json` |
| `fpga/board/vgg16/preprocess.py` | ImageNet preprocessing, class names, top-5 printing |
| `fpga/board/vgg16/model/` | the INT8 model package, tilings, references |
| `fpga/board/driver/` | shared host driver: `nmc_driver.py`, `int_model.py`, `tiling_plan.py` |
| `fpga/scripts/quantize_model.py` | post-training quantisation to the package format |
| `fpga/scripts/classify_pc.py` | integer model (and FP32 torch) on the PC |
| `scripts/run_vgg16_conv1_1.py` | CONV1-1 of a real image through the RTL |
