<div align="center">

# NMC AI Accelerator

**A scalable, all-digital Near-Memory Computing accelerator for CNN inference: Verilog RTL, bit-exact verification and a PYNQ-Z2 FPGA prototype running VGG-16**

</div>

---

This repository implements a near-memory computing (NMC) architecture for CNN inference in synthesizable Verilog, verifies it bit-exactly against NumPy golden models, and runs the full **VGG-16** network and a small **MNIST** CNN on a **PYNQ-Z2** FPGA with the on-board ARM as host.
The architecture is based on *"A Scalable All-Digital Near-Memory Computing Architecture for Edge AIoT Applications"* (IEEE Access, 2025).

## Contents

1. [Repository layout](#repository-layout)
2. [Architecture](#architecture)
3. [Execution model](#execution-model)
4. [FPGA implementation](#fpga-implementation)
5. [Results](#results)
6. [Getting started](#getting-started)
7. [Verification](#verification)
8. [Reference](#reference)

---

## Repository layout

```text
rtl/
├── memory/      sram_macro (4096 × 32 b), sram_bank (8 interleaved macros)
├── regfile/     register files with Dirty/Valid bits, ping-pong variants, psum RF
├── pe/          mac (INT8 × INT8 → INT32), pe, pe_array (4 × 4)
├── control/
│   ├── addgen/  address generator: tile scheduler, compute sequencer, load and
│   │            store / reload generators
│   └── access/  access controller
├── nmc/         nmc_unit, perf_counters
├── postproc/    postproc_unit (max-pool → requant → ReLU), requant
├── cluster/     nmc_cluster (4 banks), nmc_regs (register block), nmc_top
└── fpga/        nmc_axi_wrapper (AXI4-Lite config + AXI4 burst memory port)
tb/
├── unit/        self-checking testbench per block
└── integration/ NMC unit, cluster and register-bus level tests
scripts/         NumPy golden models that drive the RTL simulations
fpga/
├── board/       everything copied to the PYNQ-Z2 (commands run from this folder)
│   ├── nmc.bit / nmc.hwh      bitstream and hardware handoff (same for every model)
│   ├── board_selftest.py      bring-up checks (build parameters read from nmc.hwh)
│   ├── driver/                shared host code
│   │   ├── nmc_driver.py      register / CDMA driver, network runner, functional cluster model (--sim)
│   │   ├── tiling_plan.py     layer → job / pass / round splitter
│   │   └── int_model.py       bit-exact integer model and model-package format
│   ├── vgg16/
│   │   ├── run_vgg16.py       VGG-16 runner (board, or --sim on a PC)
│   │   ├── preprocess.py      ImageNet preprocessing (resize, crop, normalise)
│   │   └── model/             quantized VGG-16: weights, requant params, tilings, references
│   ├── mnist/
│   │   ├── run_mnist.py       MNIST runner: bit-exact check, test-set accuracy/latency, own digits, web worker
│   │   ├── preprocess_mnist.py  digit photo or drawing → MNIST-style 28 × 28 input
│   │   ├── model/             quantized MNIST CNN: weights, tilings, 1000-image test subset, reference
│   │   └── samples/           sample handwritten-digit photos
│   ├── synth/model/           small synthetic network for quick tests
│   └── web/                   browser console: pick a model, upload a photo or draw a digit
├── scripts/     INT8 quantization, MNIST training/export, ImageNet class export, PC-side classification
└── vivado/
    ├── scripts/ report generation Tcl
    └── reports/ timing, utilization, power and DRC reports
docs/
├── vgg16.md     step-by-step guide: VGG-16 on the board
├── mnist.md     step-by-step guide: MNIST CNN on the board
└── images/      figures used in this README
```

---

## Architecture

The accelerator is a cluster of **4 identical slices**. Each slice is one SRAM bank, one NMC unit that computes convolutions out of that bank, and one post-processing unit that turns the INT32 output into the next layer's INT8 input. The host writes data and a layer descriptor per bank, starts a round, and gets an interrupt when every selected unit is done.

<p align="center">
  <img src="docs/images/architecture.png" alt="NMC cluster architecture" width="800">
  <br>
  <em>Figure 1: NMC cluster architecture</em>
</p>

### Memory

Each 128 KB bank has 8 single-port macros with low-order interleaving (word *w* → macro *w mod 8*). The host gets one word per cycle per bank; the NMC unit can issue one request **per macro** per cycle:

| Path | Bandwidth (4 banks × 8 macros) |
|---|---|
| NMC units | `#Banks × #Macros` = **32 words / cycle** |
| Host | `#Banks` = **4 words / cycle** |

Units never touch another bank, so there is no inter-unit arbitration. When the host and the NMC hit the same macro in the same cycle, the host wins and the NMC request is retried.

<p align="center">
  <img src="docs/images/memory.png" alt="SRAM bank organization" width="800">
  <br>
  <em>Figure 2: SRAM bank with 8 interleaved macros</em>
</p>

### NMC unit and dataflow

<p align="center">
  <img src="docs/images/nmc_unit.png" alt="NMC unit" width="800">
  <br>
  <em>Figure 3: NMC unit</em>
</p>

| Block | Role |
|---|---|
| **Tile scheduler** | Walks the OFMap in 4 × 4 output tiles; PE mask for partial edge tiles |
| **Compute sequencer** | Loop over kernel col → kernel row → input channel; one weight index + 16 IFMap RF addresses per cycle |
| **Load generator** | IFMap patch / kernel from the macros into the RFs, 8 words per cycle |
| **Store / reload generator** | PE accumulators → OFMap; OFMap partial sums → psum RF (for input-channel groups) |
| **Access controller** | Grants compute (operands valid), load (destination RF word free) and store (macro port free) |
| **Register files** | IFMap RF (8 b, 16 read ports), weight RF (8 b), psum RF (32 b); all ping-pong with per-word Dirty/Valid bits |
| **PE array** | 16 MACs, INT8 × INT8 → INT32 |
| **Perf counters** | total, MAC, stall, blocked cycles and MAC operations (48-bit) |

The dataflow is **Weight-Unicast, Output-Stationary**: each cycle one kernel weight is shared by all 16 PEs together with 16 different IFMap pixels, and each PE accumulates one output pixel.

```text
for each 4 × 4 output tile:
    load the IFMap patch                                 (reused by every output channel)
    for each output channel:
        load its kernel  (+ reload partial sums if accumulating a later Cin group)
        for ic, kr, kc:  acc[16] += W[oc][ic][kr][kc] · x[16]      → 9·Cin cycles for 3 × 3
        store the 16 accumulators
```

Because the RFs are ping-pong, loading the next tile / kernel and storing the previous result overlap with compute. All addressing uses incremental pointers, with no runtime multipliers or dividers.

### Post-processing

One `postproc_unit` per bank converts an INT32 OFMap into the next layer's INT8 IFMap in place: **max-pool → requantize → ReLU**, with per-channel `{bias, mult, shift}`:

```text
y = clamp( ((x + bias) · mult + 2^(shift−1)) >> shift + zp,  lo, 127 ),   lo = zp with ReLU, else −128
```

The requant is monotone, so pooling runs first (one requant per pooled output).

### Host interface

`nmc_top` exposes one 32-bit slave port: a 512 KB SRAM window and a 4 KB register block. The register block (`nmc_regs.v`) contains `ID`, `CTRL` (conv / post-proc start), unit masks, status, W1C interrupts, requant parameter upload, and per bank a conv descriptor, a post-proc descriptor and the performance counters. The full map is documented at the top of `rtl/cluster/nmc_regs.v`.

---

## Execution model

Layers larger than one bank are split in software (`fpga/board/driver/tiling_plan.py`) into spatial tiles (`n_if`), input-channel tiles (`tc`) and kernel tiles (`tk`):

- **Job:** one spatial tile × kernel tile, owned by one bank.
- **Pass:** one run over a slice of input channels. Pass 0 stores; later passes run with `accumulate = 1` and add onto the partial OFMap.
- **Round:** up to 4 jobs, one per bank, run concurrently.

Early layers use a *spatial* policy (banks take different image tiles); deep layers use a *kernel* policy (banks take different output channels). The VGG-16 plan is in `fpga/board/vgg16/model/tilings.json`.

<p align="center">
  <img src="docs/images/vgg16_tiling.png" alt="VGG-16 tiling plan" width="800">
  <br>
  <em>Figure 4: VGG-16 tiling plan across the 4 banks</em>
</p>

---

## FPGA implementation

The design runs on a **PYNQ-Z2** (`xc7z020clg400-1`, Vivado 2025.2):

- `nmc_axi_wrapper` connects `nmc_top` to the Zynq PS: **AXI4-Lite** for registers, and **AXI4** with 256-beat bursts at one beat per clock for the SRAM window. Its interrupt goes to `IRQ_F2P`.
- An **AXI CDMA** moves tiles between DDR (`S_AXI_HP0`) and the banks.
- On the FPGA, SRAM macros map to block RAM, register files to LUTRAM, and MACs to DSP48E1 slices.
- Conv layers, ReLU and max-pool run on the accelerator; the FC layers run on the ARM.

<p align="center">
  <img src="docs/images/vivado_block_design.png" alt="Vivado block design" width="800">
  <br>
  <em>Figure 5: Vivado block design</em>
</p>

<p align="center">
  <img src="docs/images/schematic.png" alt="Schematic" width="800">
  <br>
  <em>Figure 6: Schematic</em>
</p>

<div align="center">

| Interface | Base address |
|---|---|
| Registers | `0x4000_0000` (4 KB) |
| SRAM window | `0x4008_0000` (512 KB) |
| AXI CDMA | `0x7E20_0000` |

</div>

<div align="center">

**Implementation results** (full reports in [`fpga/vivado/reports/`](fpga/vivado/reports/))

| Clock | WNS | LUT | FF | BRAM (36 Kb) | DSP | Power |
|---|---|---|---|---|---|---|
| 71.43 MHz | +1.554 ns | 34,906 (65.6 %) | 22,402 (21.1 %) | 132 (94.3 %) | 72 (32.7 %) | 1.62 W |

</div>

---

## Results

Measured on the PYNQ-Z2 with `run_vgg16.py`, 4 banks at 71.43 MHz (step-by-step guide: [`docs/vgg16.md`](docs/vgg16.md)):

| | |
|---|---|
| Network | VGG-16, ImageNet, INT8 weights and activations |
| Hardware | 4 banks, 64 PEs, 71.43 MHz (peak 9.14 GOPS) |
| Time per image | **11.05 s** input tensor → logits (11.18 s including JPEG decode / resize) |
| NMC compute | 387,958,208 cycles = 5.43 s for 15.35 G MACs → **5.65 GOPS** compute-only |
| Data movement | 90.8 M words over DMA |
| Correctness | **Bit-exact** with the integer reference on every layer (`--ref`) |
| Example | ant image → top-1 *ant* (98.8 %) |

Where the 11.05 s goes (host-side wall time):

| Load + descriptors | Conv run | Post-proc | Drain | FC (ARM) |
|---|---|---|---|---|
| 2.05 s | 6.14 s | 0.43 s | 0.47 s | 1.25 s |

ARM-side preparation of the next tiles (3.82 s) overlaps with accelerator runs. The 13 conv layers take 0.37 to 1.22 s each, and the three FC layers 1.24 s together.

<p align="center">
  <img src="docs/images/vgg16_run.png" alt="VGG-16 run on the PYNQ-Z2" width="800">
  <br>
  <em>Figure 7: Per-layer log of a VGG-16 run on the PYNQ-Z2</em>
</p>

### MNIST CNN

A small digit classifier on the same bitstream: conv1 (1 → 16) and conv2 (16 → 32), each 3 × 3 + ReLU + 2 × 2 max-pool on the NMC, then fc1 (1568 → 64) and fc2 (64 → 10) on the ARM. Step-by-step guide: [`docs/mnist.md`](docs/mnist.md).

| | |
|---|---|
| Work per image | 1.12 M MACs (91 % on the NMC) |
| Accuracy on the PYNQ-Z2, first 1000 test images | **99.10 %**, all 1000 predictions identical to the INT8 model (bit-exact) |
| Accuracy, all 10,000 test images (INT8 model) | 99.03 % (float model: 99.01 %) |
| Latency on the PYNQ-Z2 | **30.1 ms** per image (input tensor → logits), **33 images/s** |
| NMC compute | 34,808 cycles = 0.49 ms per image; the rest is ARM-side Python |
| Verification | RTL bit-exact for both conv layers (random data and real digits) |

In the web console you can draw a digit on the screen and have the board recognise it.

---

## Getting started

### Requirements

| For | Needs |
|---|---|
| Simulation | Icarus Verilog ≥ 11 (`-g2012`), Python ≥ 3.8, NumPy, Pillow |
| FPGA | PYNQ-Z2 with a PYNQ image; Vivado 2025.2 only to rebuild |

```bash
git clone https://github.com/Maanas-Khatokar-N/nmc-ai-accelerator.git
cd nmc-ai-accelerator
mkdir -p sim/build sim/data sim/waveform
```

### Simulation

Any testbench compiles against the whole RTL tree:

```bash
iverilog -g2012 -o sim/build/milestone1.vvp tb/integration/milestone1_tb.v $(find rtl -name '*.v')
vvp sim/build/milestone1.vvp
```

Run all unit tests:

```bash
for t in tb/unit/*_tb.v; do
  n=$(basename $t .v)
  iverilog -g2012 -o sim/build/$n.vvp $t tb/unit/register_file_ref.v $(find rtl -name '*.v') && \
  echo -n "$n: " && vvp sim/build/$n.vvp | grep -v finish | tail -1
done
```

Golden-model regressions (random layers, RTL vs NumPy, bit-exact):

```bash
python3 scripts/layer_golden.py                 # conv layers on one NMC unit (--cg 2 forces Cin groups)
python3 scripts/tiled_layer_golden.py --small   # tiled layers on the 4-bank cluster
python3 scripts/postproc_golden.py              # post-processing unit
python3 scripts/cluster_pp_golden.py            # post-processing on all banks
python3 scripts/run_vgg16_conv1_1.py --image path/to/image.jpg   # VGG-16 CONV1-1 through the RTL
python3 scripts/run_mnist_rtl.py --index 0      # a real MNIST digit through the RTL conv layers
```

### Run on a PC (no board)

```bash
# integer model on any image
python3 fpga/scripts/classify_pc.py --model fpga/board/vgg16/model --image cat.jpg

# full host flow against a software model of the cluster, checked layer by layer
python3 fpga/board/vgg16/run_vgg16.py --sim --ref fpga/board/vgg16/model/ref.npz

# MNIST: train + quantise + export (NumPy only, ~2 min), then the host flow on the cluster model
python3 fpga/scripts/train_mnist.py
python3 fpga/board/mnist/run_mnist.py --sim --test 1000

# web console without a board (MNIST drawing runs on the cluster model): set "demo": true in config.json
cd fpga/board/web && python3 server.py
```

### Run on the PYNQ-Z2

Copy `fpga/board/` to the board, then from that folder:

```bash
sudo -E python3 board_selftest.py --bit nmc.bit          # bring-up checks (build parameters from nmc.hwh)
```

VGG-16 ([`docs/vgg16.md`](docs/vgg16.md)):

```bash
sudo -E python3 vgg16/run_vgg16.py --bit nmc.bit --mhz 71.43 --image ball.jpg
sudo -E python3 vgg16/run_vgg16.py --bit nmc.bit --mhz 71.43 --ref vgg16/model/ref.npz      # bit-exact check
```

MNIST, same bitstream ([`docs/mnist.md`](docs/mnist.md)):

```bash
sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --ref mnist/model/ref.npz      # bit-exact check
sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --test 1000                    # accuracy + latency
sudo -E python3 mnist/run_mnist.py --bit nmc.bit --mhz 71.43 --image mnist/samples/digit_7.png --show
```

Browser console (choose VGG-16 or MNIST; for MNIST draw a digit or upload a photo):

```bash
cd web && sudo python3 server.py        # then open http://<board-ip>:8080
```

See [`fpga/board/web/README.md`](fpga/board/web/README.md).

To regenerate the Vivado reports, open the implemented run and `source fpga/vivado/scripts/generate_reports.tcl`.

---

## Verification

| Level | Testbenches |
|---|---|
| Blocks | `sram_macro`, `sram_bank`, `register_file*`, `psum_rf_pp`, `pe_array`, `access_controller`, `store_reload_generator`, `perf_counters` |
| Host interface | `nmc_regs`, `nmc_axi_wrapper` |
| NMC unit | `milestone1`, `address_generator`, `rf_pe_integration`, `layer_golden` |
| Cluster | `cluster`, `postproc`, `cluster_pp`, `nmc_regs_cluster` |
| Networks | `run_mnist_rtl.py` (MNIST conv layers through the RTL cluster) |
| Board | `board_selftest.py`, `run_vgg16.py --ref`, `run_mnist.py --ref` / `--test` |

Integration tests can inject random host traffic to exercise the conflict and retry paths.

---

## Reference

> **A Scalable All-Digital Near-Memory Computing Architecture for Edge AIoT Applications**, *IEEE Access*, 2025.
