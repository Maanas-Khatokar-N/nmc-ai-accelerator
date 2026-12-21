<div align="center">

# NMC AI Accelerator

**A scalable, all-digital Near-Memory Computing accelerator for CNN inference: Verilog RTL, bit-exact verification and a PYNQ-Z2 FPGA prototype running VGG-16**

</div>

---

This repository implements a near-memory computing (NMC) architecture for CNN inference in synthesizable Verilog, verifies it bit-exactly against NumPy golden models, and runs the full **VGG-16** network on a **PYNQ-Z2** FPGA with the on-board ARM as host. The architecture is based on *"A Scalable All-Digital Near-Memory Computing Architecture for Edge AIoT Applications"* (IEEE Access, 2025).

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
├── control/     address generator (tile scheduler, compute sequencer, load / store / reload
│                generators) and access controller
├── nmc/         nmc_unit, perf_counters
├── postproc/    postproc_unit (max-pool → requant → ReLU), requant
├── cluster/     nmc_cluster (4 banks), nmc_regs (register block), nmc_top
└── fpga/        nmc_axi_wrapper (AXI4-Lite config + AXI4 burst memory port)
tb/
├── unit/        self-checking testbench per block
└── integration/ NMC unit, cluster and register-bus level tests
scripts/         NumPy golden models that drive the RTL simulations
fpga/
├── board/       bitstream (nmc.bit / .hwh), driver, VGG-16 runner, self-test, models, web console
├── scripts/     INT8 quantization, PC-side classification
└── vivado/      report scripts and implementation reports
```

---

## Architecture

The accelerator is a cluster of **4 identical slices**. Each slice is one SRAM bank, one NMC unit that computes convolutions out of that bank, and one post-processing unit that turns the INT32 output into the next layer's INT8 input. The host writes data and a layer descriptor per bank, starts a round, and gets an interrupt when every selected unit is done.

<!-- TODO: add image at docs/images/architecture.png -->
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

<!-- TODO: add image at docs/images/memory.png -->
<p align="center">
  <img src="docs/images/memory.png" alt="SRAM bank organization" width="800">
  <br>
  <em>Figure 2: SRAM bank with 8 interleaved macros</em>
</p>

### NMC unit and dataflow

<!-- TODO: add image at docs/images/nmc_unit.png -->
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

Layers larger than one bank are split in software (`fpga/board/tiling_plan.py`) into spatial tiles (`n_if`), input-channel tiles (`tc`) and kernel tiles (`tk`):

- **Job:** one spatial tile × kernel tile, owned by one bank.
- **Pass:** one run over a slice of input channels. Pass 0 stores; later passes run with `accumulate = 1` and add onto the partial OFMap.
- **Round:** up to 4 jobs, one per bank, run concurrently.

Early layers use a *spatial* policy (banks take different image tiles); deep layers use a *kernel* policy (banks take different output channels). The VGG-16 plan is in `fpga/board/models/vgg16/tilings.json`.

---

## FPGA implementation

The design runs on a **PYNQ-Z2** (`xc7z020clg400-1`, Vivado 2025.2):

- `nmc_axi_wrapper` connects `nmc_top` to the Zynq PS: **AXI4-Lite** for registers, and **AXI4** with 256-beat bursts at one beat per clock for the SRAM window. Its interrupt goes to `IRQ_F2P`.
- An **AXI CDMA** moves tiles between DDR (`S_AXI_HP0`) and the banks.
- On the FPGA, SRAM macros map to block RAM, register files to LUTRAM, and MACs to DSP48E1 slices.
- Conv layers, ReLU and max-pool run on the accelerator; the FC layers run on the ARM.

<!-- TODO: add image at docs/images/vivado_block_design.png -->
<p align="center">
  <img src="docs/images/vivado_block_design.png" alt="Vivado block design" width="800">
  <br>
  <em>Figure 4: Vivado block design</em>
</p>

<!-- TODO: add image at docs/images/schematic.png -->
<p align="center">
  <img src="docs/images/schematic.png" alt="Schematic" width="800">
  <br>
  <em>Figure 5: Schematic</em>
</p>

| Interface | Base address |
|---|---|
| Registers | `0x4000_0000` (4 KB) |
| SRAM window | `0x4008_0000` (512 KB) |
| AXI CDMA | `0x7E20_0000` |

**Implementation results** (full reports in [`fpga/vivado/reports/`](fpga/vivado/reports/)):

| Clock | WNS | LUT | FF | BRAM (36 Kb) | DSP | Power |
|---|---|---|---|---|---|---|
| 71.43 MHz | +1.554 ns | 34,906 (65.6 %) | 22,402 (21.1 %) | 132 (94.3 %) | 72 (32.7 %) | 1.62 W |

---

## Results

| | |
|---|---|
| Network | VGG-16, ImageNet, INT8 weights and activations |
| Hardware | 4 banks, 64 PEs, 71.43 MHz |
| Time per image | **≈ 10.5 s** (input tensor → logits) |
| Correctness | **Bit-exact** with the integer reference on every layer |
| Example | `ball.jpg` → top-1 *baseball* |

In simulation, the basic milestone (a 4 × 4 tile with a 3 × 3 kernel) produces all 16 outputs in **9 compute cycles**.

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
```

### Run on a PC (no board)

```bash
# integer model on any image
python3 fpga/scripts/classify_pc.py --model fpga/board/models/vgg16 --image cat.jpg \
        --classes fpga/board/models/vgg16/classes.txt

# full host flow against a software model of the cluster, checked layer by layer
python3 fpga/board/run_vgg16.py --sim --model fpga/board/models/vgg16 --ref fpga/board/models/vgg16/ref.npz
```

### Run on the PYNQ-Z2

Copy `fpga/board/` to the board, then from that folder:

```bash
sudo -E python3 board_selftest.py --bit nmc.bit          # bring-up checks

sudo -E python3 run_vgg16.py --bit nmc.bit --banks 4 --model models/vgg16 \
     --classes models/vgg16/classes.txt --cdma-base 0x7E200000 --mhz 71.43 --image ball.jpg

sudo -E python3 run_vgg16.py --bit nmc.bit --model models/vgg16 --ref models/vgg16/ref.npz --mhz 71.43   # bit-exact check
```

A browser interface is also included: see [`fpga/board/web/README.md`](fpga/board/web/README.md).

To regenerate the Vivado reports, open the implemented run and `source fpga/vivado/scripts/generate_reports.tcl`.

---

## Verification

| Level | Testbenches |
|---|---|
| Blocks | `sram_macro`, `sram_bank`, `register_file*`, `psum_rf_pp`, `pe_array`, `access_controller`, `store_reload_generator`, `perf_counters` |
| Host interface | `nmc_regs`, `nmc_axi_wrapper` |
| NMC unit | `milestone1`, `address_generator`, `rf_pe_integration`, `layer_golden` |
| Cluster | `cluster`, `postproc`, `cluster_pp`, `nmc_regs_cluster` |
| Board | `board_selftest.py`, `run_vgg16.py --ref` |

Integration tests can inject random host traffic to exercise the conflict and retry paths.

---

## Reference

> **A Scalable All-Digital Near-Memory Computing Architecture for Edge AIoT Applications**, *IEEE Access*, 2025.
