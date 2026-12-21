<div align="center">

# NMC AI Accelerator

### A scalable, all-digital Near-Memory Computing accelerator for CNN inference: RTL, verification and FPGA deployment

![Verilog](https://img.shields.io/badge/RTL-Verilog--2005%20%2F%20SV--2012-blue)
![Simulator](https://img.shields.io/badge/sim-Icarus%20Verilog-orange)
![FPGA](https://img.shields.io/badge/FPGA-PYNQ--Z2%20(xc7z020)-red)
![Vivado](https://img.shields.io/badge/Vivado-2025.2-informational)
![Model](https://img.shields.io/badge/model-VGG--16%20INT8-success)
![Status](https://img.shields.io/badge/VGG--16%20on%20board-bit--exact-brightgreen)

<!-- IMAGE (hero): docs/images/hero.png
     A wide banner: the PYNQ-Z2 board on the left, the web console showing a top-5 prediction on the right.
     Uncomment the line below once the file exists. -->
<!-- <img src="docs/images/hero.png" width="900" alt="NMC accelerator running VGG-16 on a PYNQ-Z2"> -->

</div>

---

This repository contains a complete, synthesizable Verilog implementation of a **near-memory computing (NMC) architecture for CNN inference**, the testbenches and NumPy golden models that verify it bit-exactly, and an **FPGA prototype on the PYNQ-Z2** that runs the full **VGG-16** network on real images.

The architecture follows the paper *"A Scalable All-Digital Near-Memory Computing Architecture for Edge AIoT Applications"* (IEEE Access, 2025). Processing elements sit next to each SRAM bank and read many memory macros per cycle, so convolution data moves over a wide, short path instead of the narrow host bus.

## Highlights

| | |
|---|---|
| **Compute** | 4 banks × 1 NMC unit × 16 PEs (4×4) = **64 INT8 MACs / cycle**, INT32 accumulation |
| **Dataflow** | **Weight-Unicast, Output-Stationary**: one kernel weight per cycle shared by 16 PEs, each PE owns one output pixel |
| **Memory** | 4 × 128 KB banks, each split into 8 interleaved 16 KB macros → 8× the host bandwidth inside a bank, 32× across the cluster |
| **Control** | Per-unit address generator (tile scheduler, compute sequencer, load, store and reload generators) with no runtime multipliers or dividers |
| **Overlap** | Ping-pong IFMap / weight / psum register files: loading, computing and storing run concurrently |
| **Inter-layer** | On-chip post-processing per bank: max-pool → requantize → ReLU, INT32 → INT8 in place |
| **Large Cin** | Input-channel groups with partial-sum reload (`accumulate` mode) |
| **Host interface** | Memory-mapped register block (descriptors, masks, IRQ, 48-bit perf counters) + AXI4 / AXI4-Lite wrapper |
| **FPGA** | PYNQ-Z2 (Zynq-7020) at **71.43 MHz**, timing met, ARM Cortex-A9 as host, AXI CDMA for bulk transfers |
| **Result** | Full VGG-16 (13 conv layers on the NMC, 3 FC layers on the ARM) in **≈ 10.5 s per image**, **bit-exact** against the integer reference |

---

## Table of contents

1. [Repository layout](#1-repository-layout)
2. [Architecture](#2-architecture)
   - [System view](#21-system-view) · [SRAM bank](#22-sram-bank-and-memory-bandwidth) · [NMC unit](#23-nmc-unit) · [PE array and dataflow](#24-pe-array-and-dataflow) · [Address generator](#25-address-generator) · [Access controller](#26-access-controller) · [Register files](#27-register-files) · [Post-processing unit](#28-post-processing-unit) · [Register interface](#29-register-interface-and-address-map) · [Performance counters](#210-performance-counters)
3. [Execution model: tiling, banks and channel groups](#3-execution-model)
4. [Quantization and the integer model](#4-quantization-and-the-integer-model)
5. [FPGA implementation (PYNQ-Z2)](#5-fpga-implementation-pynq-z2)
6. [Board software stack](#6-board-software-stack)
7. [Results](#7-results)
8. [Getting started](#8-getting-started)
9. [Verification](#9-verification)
10. [Design parameters](#10-design-parameters)
11. [Reference](#11-reference)

---

## 1. Repository layout

```text
nmc-ai-accelerator/
├── rtl/                              Synthesizable RTL (no initial blocks, no sim-only constructs)
│   ├── memory/
│   │   ├── sram_macro.v              1-port synchronous SRAM macro (4096 × 32 b)
│   │   └── sram_bank.v               8 interleaved macros, host port + per-macro NMC port
│   ├── regfile/
│   │   ├── register_file.v           multi-port RF with per-word Dirty/Valid bits (LUTRAM-friendly)
│   │   ├── register_file_pp.v        ping-pong pair of register files
│   │   └── psum_rf_pp.v              ping-pong partial-sum RF (32 b, 16 words)
│   ├── pe/
│   │   ├── mac.v                     INT8 × INT8 → INT32 MAC (maps to DSP48)
│   │   ├── pe.v                      PE = MAC + mask / clear / psum load
│   │   └── pe_array.v                4 × 4 array, weight broadcast or per-PE weights
│   ├── control/
│   │   ├── addgen/
│   │   │   ├── address_generator.v   wrapper + layer FSM (tile → oc → compute → store)
│   │   │   ├── tile_scheduler.v      walks OFMap in 4 × 4 tiles, edge masks
│   │   │   ├── compute_sequence.v    kernel col → row → channel loop, 16 RF read addresses
│   │   │   ├── load_generator.v      SRAM macros → IFMap RF / weight RF
│   │   │   └── store_reload_generator.v  PE accumulators ↔ OFMap macros / psum RF
│   │   └── access/
│   │       └── access_controller.v   compute / load / store grants, access window
│   ├── nmc/
│   │   ├── nmc_unit.v                one NMC unit (address gen + 3 RFs + access ctrl + PE array)
│   │   └── perf_counters.v           cycle / MAC / stall / blocked counters
│   ├── postproc/
│   │   ├── postproc_unit.v           max-pool → requant → ReLU engine, one per bank
│   │   └── requant.v                 6-stage requantizer pipeline
│   ├── cluster/
│   │   ├── nmc_cluster.v             N × (sram_bank + nmc_unit + postproc_unit)
│   │   ├── nmc_regs.v                register block (descriptors, masks, IRQ, perf, requant params)
│   │   └── nmc_top.v                 nmc_regs + nmc_cluster behind one bus port
│   └── fpga/
│       └── nmc_axi_wrapper.v         AXI4-Lite (config) + AXI4 burst (SRAM) slave for Zynq
│
├── tb/
│   ├── unit/                         self-checking unit testbenches (one per block)
│   └── integration/                  unit / cluster / register-bus level end-to-end tests
│
├── scripts/                          NumPy golden models that generate stimulus, run iverilog and compare
│   ├── layer_golden.py               whole conv layer on one NMC unit (incl. Cin groups)
│   ├── tiled_layer_golden.py         tiled layer across the 4-bank cluster
│   ├── postproc_golden.py            post-processing unit
│   ├── cluster_pp_golden.py          post-processing on all banks of the cluster
│   └── run_vgg16_conv1_1.py          VGG-16 CONV1-1 on a real image through the RTL cluster
│
└── fpga/
    ├── board/                        everything that is copied to the PYNQ-Z2
    │   ├── nmc.bit / nmc.hwh         bitstream + hardware handoff
    │   ├── nmc_driver.py             runtime (CDMA / MMIO hardware backend + software SimBoard)
    │   ├── run_vgg16.py              whole-network inference
    │   ├── board_selftest.py         bring-up ladder (ids → regs → sram → … → layer → burst)
    │   ├── int_model.py              bit-exact integer model + model-package format
    │   ├── preprocess.py             ImageNet preprocessing (PIL + NumPy, matches torchvision)
    │   ├── tiling_plan.py            spatial / channel / kernel tiling and bank partitioning
    │   ├── models/vgg16/             quantized VGG-16 package (+ references for 2 images)
    │   ├── models/synth/             small synthetic 7-layer network for quick checks
    │   └── web/                      browser console: upload an image, run it on the board
    ├── scripts/
    │   ├── quantize_model.py         post-training INT8 quantization (NumPy)
    │   ├── classify_pc.py            run the integer model on a PC, write board references
    │   └── export_imagenet_classes.py
    └── vivado/
        ├── scripts/                  report generation Tcl (utilization, timing, power, …)
        └── reports/                  implementation reports of the current bitstream
```

---

## 2. Architecture

### 2.1 System view

The accelerator is a **cluster of identical slices**. Each slice is one SRAM bank, one NMC unit that computes convolutions out of that bank, and one post-processing unit that turns the bank's INT32 output into the next layer's INT8 input. The host (a RISC-V core in an SoC, or the ARM on the FPGA) writes data into the banks, programs a layer descriptor per bank and starts a *round*; every selected unit runs concurrently and an interrupt fires when all of them are done.

```mermaid
flowchart TB
    HOST["Host CPU<br/>(RISC-V core / Zynq ARM)"]
    subgraph TOP["nmc_top"]
        REGS["nmc_regs<br/>descriptors · masks · IRQ<br/>requant params · perf counters"]
        subgraph CL["nmc_cluster"]
            direction LR
            subgraph B0["Bank 0"]
                S0[("sram_bank<br/>8 × 16 KB macros")]
                U0["nmc_unit<br/>16 PEs"]
                P0["postproc_unit"]
            end
            subgraph B1["Bank 1"]
                S1[("sram_bank")]
                U1["nmc_unit"]
                P1["postproc_unit"]
            end
            subgraph B2["Bank 2"]
                S2[("sram_bank")]
                U2["nmc_unit"]
                P2["postproc_unit"]
            end
            subgraph B3["Bank 3"]
                S3[("sram_bank")]
                U3["nmc_unit"]
                P3["postproc_unit"]
            end
        end
    end
    HOST -- "32-bit bus<br/>(1 word / cycle / bank)" --> REGS
    HOST -- "SRAM window" --> S0 & S1 & S2 & S3
    U0 <-- "8 words / cycle" --> S0
    U1 <--> S1
    U2 <--> S2
    U3 <--> S3
    P0 <--> S0
    P1 <--> S1
    P2 <--> S2
    P3 <--> S3
    REGS --> CL
    CL -- "irq" --> HOST
```

<!-- IMAGE (optional): docs/images/system_architecture.png
     A polished block diagram of the same system (e.g. the one from your presentation).
     <img src="docs/images/system_architecture.png" width="800"> -->

Key properties:

- **No inter-unit arbitration.** A unit only ever touches its own bank, so the four units never contend with each other.
- **Host is never stalled.** The only contention is host vs. NMC on the same macro of the same bank; the host always wins and the NMC request is retried on the next cycle (fine-grained conflict resolution).
- **Conv and post-proc share the bank port.** A conv round and a post-proc round are mutually exclusive, so the port is a plain mux.

### 2.2 SRAM bank and memory bandwidth

Each bank (`sram_bank.v`) is built from `NUM_MACROS = 8` single-port macros (`sram_macro.v`, 4096 × 32 bit = 16 KB), giving 128 KB per bank and 512 KB for the cluster. Word addresses are **low-order interleaved**: word *w* lives in macro *w mod 8* at local address *w / 8*.

```text
                 host / RISC-V core port: 1 word per cycle
                              │
           ┌──────────────────┴──────────────────┐
           │   bank decode  (macro = addr[2:0])  │
           └──┬─────┬─────┬─────┬─────┬─────┬─────┬─────┬──┘
           ┌──▼─┐┌──▼─┐┌──▼─┐┌──▼─┐┌──▼─┐┌──▼─┐┌──▼─┐┌──▼─┐
 word w →  │ M0 ││ M1 ││ M2 ││ M3 ││ M4 ││ M5 ││ M6 ││ M7 │   16 KB each
           │0,8 ││1,9 ││2,10││3,11││4,12││5,13││6,14││7,15│   (word index)
           └──▲─┘└──▲─┘└──▲─┘└──▲─┘└──▲─┘└──▲─┘└──▲─┘└──▲─┘
              └─────┴─────┴─────┴──┬──┴─────┴─────┴─────┘
                     NMC port: one independent request PER MACRO per cycle
```

| Access path | Bandwidth | Paper |
|---|---|---|
| NMC units | `#Banks × #Macros` = 4 × 8 = **32 words / cycle** | Eq. 1 |
| Host core | `#Banks` = **4 words / cycle** | Eq. 2 |

Timing: single-cycle access, read data one cycle after a granted read, `nmc_grant` / `nmc_blocked` combinational from the two requests. The macro has no reset and no initial contents, so it maps directly to a foundry SRAM macro or FPGA block RAM.

### 2.3 NMC unit

`nmc_unit.v` is the compute engine attached to one bank.

```mermaid
flowchart LR
    DESC["Layer descriptor<br/>(from nmc_regs)"] --> AG
    subgraph NU["nmc_unit"]
        AG["address_generator<br/>tile scheduler · compute sequencer<br/>load gen · store gen · reload gen"]
        AC["access_controller<br/>compute / load / store grants"]
        IRF["IFMap RF (ping-pong)<br/>8 b · 16 read ports"]
        WRF["Weight RF (ping-pong)<br/>8 b · 1 read port"]
        PRF["Psum RF (ping-pong)<br/>32 b · 16 words"]
        PE["pe_array<br/>4 × 4 PEs"]
        MUX["store data mux"]
        PC["perf_counters"]
        AG -- "RF read addrs<br/>weight index" --> IRF & WRF
        AG -- "load / store / reload<br/>requests" --> AC
        AC -- "mac_en · psum_load<br/>mask · clear" --> PE
        IRF -- "16 pixels" --> PE
        WRF -- "1 weight" --> PE
        PRF -- "16 psums" --> PE
        PE -- "16 accumulators" --> MUX
        AC -.-> PC
    end
    SRAM[("sram_bank<br/>NMC port<br/>8 macros")]
    AC <-- "req / grant" --> SRAM
    SRAM -- "rdata[7:0]" --> IRF & WRF
    SRAM -- "rdata[31:0]" --> PRF
    MUX -- "wdata" --> SRAM
```

The unit's job for one layer, as executed by the address generator FSM:

```text
for each output tile (4 × 4 OFMap pixels):
    flush IFMap RF; load the IFMap patch of this tile         ← reused by every output channel
    for each output channel:
        flush weight RF + psum RF half; load this channel's kernel
        if accumulate: reload this tile's partial OFMap into the psum RF → psum_load into PEs
        compute: for ic, kr, kc → 1 weight × 16 pixels per cycle (all Cin of the group in the PE)
        store the 16 accumulators to the OFMap region
```

Because every RF is ping-pong, the **next** tile's patch and the **next** channel's kernel are loaded while the current one computes, and the store of one channel overlaps the compute of the next.

<!-- IMAGE (optional): docs/images/nmc_unit_timeline.png
     A waveform / Gantt screenshot showing load, compute and store overlapping
     (e.g. a GTKWave capture of address_generator_tb). -->

### 2.4 PE array and dataflow

`pe_array.v` holds 16 PEs in a 4 × 4 grid (PE *i* → row *i/4*, column *i%4*). Each PE is a MAC (`mac.v`) with:

| Control | Effect (priority high → low) |
|---|---|
| `rst` / `clear` | accumulator ← 0 (synchronous, so the accumulator maps into a DSP48) |
| `psum_load` | accumulator ← `psum_in` (partial sum reloaded from the OFMap) |
| `mac_en` | accumulator ← accumulator + a × b |
| `mask = 0` | PE ignores `mac_en` / `psum_load` and holds (edge tiles that hang past the OFMap) |

**Weight-Unicast, Output-Stationary.** Each cycle one kernel weight is sent to all 16 PEs together with 16 different IFMap pixels; each PE accumulates one output pixel until its full receptive field (all kernel positions of all input channels in the group) has been reduced, then the 16 results are stored.

```text
 cycle t:  weight W[oc][ic][kr][kc] ──────────────┬───────┬───────┬───────┐
                                                  ▼       ▼       ▼       ▼
           IFMap RF ── x(r0+kr, c0+kc) ──▶ [PE0]   [PE1]   [PE2]   [PE3]     each PE: acc += W · x
                    ── x(r0+kr, c1+kc) ──▶ [PE4]   [PE5]   [PE6]   [PE7]
                    ── …               ──▶ [PE8]   [PE9]   [PE10]  [PE11]
                    ──                 ──▶ [PE12]  [PE13]  [PE14]  [PE15]
           (16 independent RF read ports: one pixel per PE, stride-aware addressing)

 A 3 × 3 kernel with Cin channels in the group → 9 · Cin MAC cycles per (tile, output channel).
```

For example, the basic milestone (6 × 6 IFMap, 3 × 3 kernel) produces all 16 outputs of a 4 × 4 tile in exactly **9 compute cycles**. A `WEIGHT_BROADCAST = 0` mode (one weight per PE) is also available in the array for weight-parallel / fully-connected use.

<!-- IMAGE (recommended): docs/images/worked_example_6x6.png
     The 6×6 IFMap / 3×3 kernel / 4×4 OFMap worked example from your presentation:
     which pixel each PE reads in each of the 9 cycles. -->

### 2.5 Address generator

`address_generator.v` wraps five sub-generators that all read **one shared layer descriptor**. All pointers are incremental; the only multiplications are by the constants `PE_ROWS` / `PE_COLS` (shift-add), and the descriptor carries software-precomputed fields (`ofmap_rows`, `ifmap_ch_size`, `rf_row_step`, …), so there are no runtime multipliers or dividers.

| Sub-block | File | Role |
|---|---|---|
| Tile scheduler | `tile_scheduler.v` | Walks the OFMap in 4 × 4 tiles (row-major); outputs tile origin, IFMap / OFMap origin addresses, `valid_rows` / `valid_cols` and the 16-bit PE mask for partial edge tiles |
| Compute sequencer | `compute_sequence.v` | Loop *kernel col → kernel row → input channel*; per cycle outputs the weight-RF index and 16 IFMap-RF read addresses `bp + pr·rf_row_step + pc·S` |
| Load generator | `load_generator.v` | Moves the IFMap patch (`[ch][row][col]`) or one output channel's kernel (`[ic][kr][kc]`) from the macros into the RFs, 8 words per cycle in aligned groups; requests lost to the host are retried |
| Store generator | `store_reload_generator.v` (`reload = 0`) | PE accumulators → OFMap, one PE row per step so the words always hit distinct macros |
| Reload generator | `store_reload_generator.v` (`reload = 1`) | OFMap partial sums → psum RF, for input-channel groups after the first |

### 2.6 Access controller

`access_controller.v` owns all three grants of a unit:

| Channel | Granted when |
|---|---|
| **Compute** | All operands of the active lanes are valid (V = 1) in the RFs → `mac_en` (and `psum_load` in accumulate mode) |
| **Load** | The RF word the request will write is **free (V = 0)** and the access window is open; checked at request time because SRAM data returns one cycle later |
| **Store** | The access window is open and the macro port is not taken by the host; per macro, store wins over load |

An optional **access window** (`WIN_ALLOW` / `WIN_BLOCK`) reproduces the paper's *access allowed / blocked by configuration* states by gating only memory requests; compute never touches the SRAM port. Status outputs (`mem_access_allowed`, `mem_blocked_cfg`, `mem_blocked_core`, `ld_blocked_busy`) expose the paper's memory-control states.

### 2.7 Register files

`register_file.v` keeps a **Dirty / Valid** bit per word: a word becomes valid when written, and is freed when its last consumer reads it (`read_last`), which is what lets the load channel refill a word while the rest of the file is still being computed on.

| RF | Width | Depth | Read ports | Holds |
|---|---|---|---|---|
| IFMap RF | 8 b | 256 / half | 16 (one per PE) | IFMap patch of the current tile, `[ch][row][col]` |
| Weight RF | 8 b | 256 / half | 1 (broadcast) | kernel of one output channel, `[ic][kr][kc]` |
| Psum RF (`psum_rf_pp.v`) | 32 b | 16 / half | 16 | partial sums reloaded from the OFMap (word *i* → PE *i*) |

All three are **ping-pong** (`register_file_pp.v`): the loader writes one half while the compute side reads the other. The psum RF follows the weight RF's half selects. With `BANKED_STORAGE = 1` the storage is split so each bank has one write port and an asynchronous read, which maps to distributed RAM (LUTRAM) on FPGAs.

### 2.8 Post-processing unit

`postproc_unit.v` (one per bank) converts a conv layer's INT32 OFMap into the next layer's INT8 IFMap directly in the bank:

```text
 OFMap (int32, [ch][row][col])                                          IFMap for next layer
        │                                                                 (int8 in low byte,
        ▼                                                                  dense [ch][row][col])
 ┌─────────────┐   ┌────────────┐   ┌──────────────────────────────┐   ┌──────────┐   ┌─────────────┐
 │ read engine │──▶│ window max │──▶│ requant + ReLU (6 stages)    │──▶│ out FIFO │──▶│ write engine│
 │ 1 req/cycle │   │ pool k × k │   │ per-channel {bias,mult,shift}│   │ (credit) │   │ dst counter │
 └─────────────┘   └────────────┘   └──────────────────────────────┘   └──────────┘   └─────────────┘
```

`requant.v` computes

$$y = \mathrm{clamp}\Big(\big((x + \text{bias}) \cdot \text{mult} + 2^{\,\text{shift}-1}\big) \gg \text{shift} \;+\; zp,\;\; lo,\; 127\Big), \qquad lo = \begin{cases} zp & \text{ReLU} \\ -128 & \text{otherwise}\end{cases}$$

with an unsigned per-channel `mult`. Because this chain is monotone, **max-pool runs before requant** (one requant per pooled output instead of four). `pool_k = 1` gives requant + ReLU only; `pool_k = 2` gives 2 × 2 / stride-2 max-pooling. Per-channel parameters are written once through the `QP_*` registers and broadcast to every selected bank.

### 2.9 Register interface and address map

`nmc_top.v` exposes one 32-bit slave port: the SRAM window and the 4 KB register block (`nmc_regs.v`).

<details>
<summary><b>Global registers</b> (offset from register base)</summary>

| Offset | Name | Access | Description |
|---|---|---|---|
| `0x00` | `ID` | RO | `0x4E4D0001` |
| `0x04` | `CTRL` | WO | `[0]` CONV_START, `[1]` PP_START (self-clearing) |
| `0x08` | `UNIT_MASK` | RW | conv units taking part in the round |
| `0x0C` | `PP_MASK` | RW | post-proc units taking part in the round |
| `0x10` | `STATUS` | RO | `[0]` CONV_ACTIVE, `[1]` PP_ACTIVE |
| `0x14` / `0x18` | `UNIT_BUSY` / `PP_BUSY` | RO | per-bank busy |
| `0x1C` | `PERF_VALID` | RO | per-bank: counters hold a complete layer |
| `0x20` | `IRQ_STATUS` | RW1C | `[0]` CONV_DONE `[1]` PP_DONE `[2]` START_REJECTED `[3]` CFG_WRITE_BLOCKED |
| `0x24` | `IRQ_ENABLE` | RW | `irq = |(IRQ_STATUS & IRQ_ENABLE)` |
| `0x28` | `CONFIG` | RO | `[7:0]` NUM_BANKS, `[15:8]` CNT_W, `[31:16]` MAX_OC |
| `0x40`–`0x50` | `QP_BANK_MASK`, `QP_ADDR`, `QP_BIAS`, `QP_MULT`, `QP_SHIFT` | RW | requant parameters; writing `QP_SHIFT` commits to channel `QP_ADDR` (auto-increment) |

</details>

<details>
<summary><b>Per-bank registers</b> (offset <code>0x100 + 0x100·b</code>)</summary>

| Offset | Conv descriptor | Offset | Post-proc descriptor | Offset | Perf (RO, 48-bit LO/HI) |
|---|---|---|---|---|---|
| `0x00` | IFMAP_COLS | `0x50` | PP_SRC_BASE | `0x80` | TOTAL |
| `0x04` | KERNEL_ROWS | `0x54` | PP_DST_BASE | `0x88` | MAC |
| `0x08` | KERNEL_COLS | `0x58` | PP_SRC_COLS | `0x90` | STALL |
| `0x0C` | INPUT_CHANNELS | `0x5C` | PP_OUT_ROWS | `0x98` | BLOCKED |
| `0x10` | OUTPUT_CHANNELS | `0x60` | PP_OUT_COLS | `0xA0` | MAC_OPS |
| `0x14` | STRIDE | `0x64` | PP_CHANNELS | | |
| `0x18` | OFMAP_ROWS | `0x68` | PP_POOL_K | | |
| `0x1C` | OFMAP_COLS | `0x6C` | PP_SRC_CH_SIZE | | |
| `0x20` | WEIGHTS_PER_OC | `0x70` | PP_ROW_STEP | | |
| `0x24` | IFMAP_CH_SIZE | `0x74` | PP_TOTAL_OUT | | |
| `0x28` | OFMAP_CH_SIZE | `0x78` | PP_OUT_ZP | | |
| `0x2C` | IFMAP_ROW_STEP | `0x7C` | PP_RELU_EN | | |
| `0x30` | IFMAP_BASE | | | | |
| `0x34` | WEIGHT_BASE | | | | |
| `0x38` | OFMAP_BASE | | | | |
| `0x3C` | RF_ROW_STEP | | | | |
| `0x40` | RF_CH_STRIDE | | | | |
| `0x44` | ACCUMULATE | | | | |

</details>

**`nmc_top` byte address map (default 4 banks):**

| Range | Contents |
|---|---|
| `0x00000 – 0x7FFFF` | SRAM window, byte offset = `{bank, word_in_bank, 2'b00}` (4 × 128 KB, one element per 32-bit word) |
| `0x80000 – 0x80FFF` | register block (`nmc_regs`) |

A typical round from the host's point of view:

```text
1. write IFMap / weights into the bank(s) through the SRAM window
2. write each bank's conv descriptor (only fields that changed)
3. UNIT_MASK ← banks to run;  CTRL ← CONV_START
4. wait for IRQ (CONV_DONE) → clear IRQ_STATUS
5. QP_* ← requant params (once per layer);  PP descriptor;  PP_MASK;  CTRL ← PP_START
6. wait for IRQ (PP_DONE) → read the INT8 result (or leave it in place for the next layer)
```

### 2.10 Performance counters

`perf_counters.v` (one per unit, 48-bit) measures `cyc_total`, `cyc_load`, `cyc_compute`, `cyc_store`, `cyc_mac`, `cyc_stall`, `cyc_mem_blocked` and `mac_ops`. Derived metrics (computed in software, no divider in hardware):

| Metric | Formula |
|---|---|
| PE efficiency (layer) | `mac_ops / (16 · cyc_total)` |
| PE activity (paper) | `mac_ops / (16 · cyc_mac)` → 100 % for full tiles, lower only from edge masking |
| Throughput | `GOPS = 2 · mac_ops / (cyc_total · T_clk)` |

---

## 3. Execution model

A layer that does not fit in one bank is split in software (`fpga/board/tiling_plan.py`) using the paper's vocabulary (Sec. IV-A, Eq. 3–5, Table 1):

| Term | Meaning |
|---|---|
| `n_if` (#IFMap tiles) | the OFMap / IFMap is split into `n_if × n_if` spatial tiles |
| `tc` (#Channel tiles) | input channels are split into `tc` groups |
| `tk` (#Kernel tiles) | output channels are split into `tk` groups |
| **job** | one (spatial tile, kernel tile) pair, owned by one bank |
| **pass** | one `nmc_unit` run of a job over one input-channel slice; pass 0 stores, later passes run with `accumulate = 1` and add onto the OFMap already in the bank |
| **round** | up to 4 jobs, one per bank, running concurrently (one IRQ when all are done) |

Each bank's 128 KB is laid out as `IF region | weight region | OFMap region`, sized for the largest job in the plan. Two policies exist: **spatial** (banks take different spatial tiles) for the large early layers, and **kernel** (banks take different output-channel groups) for the small deep layers.

**Input-channel groups.** The IFMap RF holds a limited patch, so for a 3 × 3 / stride-1 layer at most a few input channels fit at once. Software runs the layer once per Cin group: group 0 stores plainly, every later group reloads the partial OFMap tile into the psum RF, loads it into the PEs (`psum_load`) and continues accumulating.

**VGG-16 tiling used on the board** (`fpga/board/models/vgg16/tilings.json`, 4 banks):

| Layer | n_if | tc | tk | Policy | Est. cycles |
|---|---:|---:|---:|---|---:|
| conv1_1 | 4 | 1 | 16 | spatial | 1,354,752 |
| conv1_2 | 8 | 4 | 2 | spatial | 28,901,376 |
| conv2_1 | 4 | 4 | 4 | spatial | 14,450,688 |
| conv2_2 | 4 | 8 | 4 | spatial | 28,901,376 |
| conv3_1 | 2 | 8 | 8 | spatial | 14,450,688 |
| conv3_2 | 2 | 16 | 8 | spatial | 28,901,376 |
| conv3_3 | 2 | 16 | 8 | spatial | 28,901,376 |
| conv4_1 | 1 | 16 | 16 | kernel | 14,450,688 |
| conv4_2 | 1 | 32 | 16 | kernel | 28,901,376 |
| conv4_3 | 1 | 32 | 16 | kernel | 28,901,376 |
| conv5_1 | 1 | 64 | 4 | kernel | 9,437,184 |
| conv5_2 | 1 | 64 | 4 | kernel | 9,437,184 |
| conv5_3 | 1 | 64 | 4 | kernel | 9,437,184 |

```bash
python3 fpga/board/tiling_plan.py --layer 1-1 --n-if 4 --tc 1 --tk 16   # the paper's CONV1-1 example
python3 fpga/board/tiling_plan.py --auto                                # search all VGG-16 layers
```

<!-- IMAGE (recommended): docs/images/tiling_conv1_1.png
     How CONV1-1 (224×224×3 → 64) is cut into 4×4 spatial tiles / 16 kernel tiles and spread over 4 banks. -->

---

## 4. Quantization and the integer model

The hardware computes a pure integer network; `fpga/board/int_model.py` is its bit-exact software twin and defines the model-package format.

| Stage | Arithmetic | Where |
|---|---|---|
| Input | float → INT8 with a per-tensor `x_scale` (symmetric) | ARM (`preprocess.py`) |
| Conv | `acc = Σ int8 · int8` → INT32, exact | NMC PE array |
| Requant + ReLU + pool | `clip(((acc + bias)·mult + 2^(shift-1)) >> shift + zp, lo, 127)`, `mult` uint16, `shift` 0–31, pool before requant | on-chip `postproc_unit` |
| FC | same arithmetic | ARM (NumPy, exact sums) |

- **Weights:** symmetric INT8 per output channel. **Activations:** symmetric INT8 per tensor (ReLU outputs use 0..127).
- **Bias** is folded into the INT32 accumulator domain; the real requant multiplier is folded into `(mult, shift)` per channel.
- `fpga/scripts/quantize_model.py` performs the post-training quantization with NumPy only (percentile calibration).
- `preprocess.py` reproduces torchvision's `VGG16_Weights.IMAGENET1K_V1` transform with PIL + NumPy (resize 256, center-crop 224, normalize), so no PyTorch is needed on the board.

A **model package** is a directory with `manifest.json` (layer list: type, name, `cin`, `cout`, `relu`, `pad`, `pool`) and one `.npy` per array (`*_w`, `*_bias`, `*_mult`, `*_shift`, final layer `*_scale`), plus `tilings.json`, `input_q.npy` and a reference `ref.npz` with every layer's expected integer output.

---

## 5. FPGA implementation (PYNQ-Z2)

### 5.1 Block design

```mermaid
flowchart LR
    subgraph PS["Zynq PS (ARM Cortex-A9, Linux + PYNQ)"]
        CPU["CPU<br/>run_vgg16.py"]
        DDR[("DDR")]
        GP0["M_AXI_GP0"]
        HP0["S_AXI_HP0"]
        IRQ["IRQ_F2P"]
    end
    subgraph PL["Programmable logic (FCLK0 = 71.43 MHz)"]
        SC1["AXI SmartConnect"]
        CDMA["AXI CDMA<br/>(axi_cdma_0)"]
        SC2["AXI SmartConnect"]
        W["nmc_axi_wrapper"]
        subgraph NT["nmc_top"]
            R["nmc_regs"]
            C["nmc_cluster<br/>4 banks · 4 NMC units<br/>4 post-proc units"]
        end
    end
    CPU --- GP0
    GP0 --> SC1
    SC1 -- "AXI4-Lite cfg (4 KB)" --> W
    SC1 -- "CDMA control" --> CDMA
    CDMA -- "AXI4 bursts (256 beats)" --> W
    CDMA --> SC2 --> HP0 --- DDR
    W --> NT
    NT -- "irq" --> IRQ
```

<!-- IMAGE (required): docs/images/vivado_block_design.png
     Screenshot of the Vivado block design (processing_system7, axi_cdma_0, smartconnects,
     nmc_axi_wrapper, proc_sys_reset). -->

`nmc_axi_wrapper.v` connects `nmc_top` to the PS:

- **`s_axi_cfg`**: AXI4-Lite, 4 KB, the `nmc_regs` map plus wrapper registers at `0xF00` (`WRAP_ID = 0x41584901`) and `0xF04` (`WRAP_CTRL[0]` = soft reset of `nmc_top`). Register errors return `SLVERR`.
- **`s_axi_mem`**: AXI4, 512 KB SRAM window, INCR / FIXED bursts up to 256 beats at **one beat per clock**; partial write strobes are handled with read-modify-write.
- Config accesses have priority over memory accesses at the single `nmc_top` port; host-vs-NMC contention is still resolved per macro inside each bank, so neither side stalls the other.
- `irq` is level-sensitive and goes to `IRQ_F2P`; it is cleared through `IRQ_STATUS` (W1C).

**Board address map** (as used by `run_vgg16.py`):

| Interface | Base address | Size |
|---|---|---|
| NMC registers (`s_axi_cfg`) | `0x4000_0000` | 4 KB |
| NMC SRAM window (`s_axi_mem`) | `0x4008_0000` | 512 KB |
| AXI CDMA control | `0x7E20_0000` | (read from `nmc.hwh` by default) |

### 5.2 FPGA-specific mapping of the RTL

The same RTL is used for simulation and the FPGA; the FPGA build relies on these mapping choices:

| Block | FPGA mapping |
|---|---|
| SRAM macros | Block RAM (36 Kb tiles) |
| Register files | Distributed RAM / LUTRAM (`BANKED_STORAGE = 1`, `ram_style = "distributed"`) |
| MAC | DSP48E1 (`use_dsp = "yes"`, synchronous reset so the accumulator sits in the DSP) |
| Requantizer | 6-stage pipeline to meet timing |
| Host bus | AXI wrapper with a burst-capable memory port fed by an AXI CDMA |
| Post-proc | Present in all 4 banks of the board build (`PP_BANKS` parameter) |

### 5.3 Implementation results

Device `xc7z020clg400-1`, Vivado 2025.2, `impl_1` (full reports in [`fpga/vivado/reports/`](fpga/vivado/reports/)).

**Resources**

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| LUT | 34,906 | 53,200 | 65.6 % |
| ├ LUT as logic | 29,781 | 53,200 | 56.0 % |
| └ LUT as memory | 5,125 | 17,400 | 29.5 % |
| Flip-flops | 22,402 | 106,400 | 21.1 % |
| BRAM (36 Kb) | 132 | 140 | 94.3 % |
| DSP48E1 | 72 | 220 | 32.7 % |

**Timing**

| Clock | Period | Frequency | WNS | TNS | WHS | THS |
|---|---:|---:|---:|---:|---:|---:|
| `clk_fpga_0` | 14.000 ns | 71.43 MHz | +1.554 ns | 0.000 | +0.016 ns | 0.000 |

All constraints met; estimated Fmax ≈ 80 MHz.

**Power** (vectorless estimate): **1.620 W** total (1.468 W dynamic, 0.152 W static).

<!-- IMAGE (recommended): docs/images/vivado_device_view.png
     Implemented design device view with the 4 banks / NMC units highlighted. -->
<!-- IMAGE (optional): docs/images/vivado_utilization.png and docs/images/vivado_timing.png
     Screenshots of the utilization and timing summary panes. -->

---

## 6. Board software stack

| File | Purpose |
|---|---|
| `nmc_driver.py` | Runtime: register map, descriptor writes (only when changed), CDMA transfers, IRQ / status handling, perf-counter readout. Backends: **`HwBoard`** (CDMA, or `--mmio` without DMA) and **`SimBoard`** (software emulation of bank memory, conv and post-proc engines; runs on any PC) |
| `run_vgg16.py` | Whole-network inference on one or many images (model loaded once), per-layer bit-exact checking against `ref.npz`, timing breakdown, optional JSON output |
| `board_selftest.py` | Bring-up ladder; every stage checked against NumPy |
| `tiling_plan.py` | Tiling / bank partitioning plan |
| `int_model.py`, `preprocess.py` | Integer model and preprocessing |
| `web/` | Zero-dependency web console (`server.py` + `static/index.html`) |

**Inference flow for one image:**

```mermaid
sequenceDiagram
    participant A as ARM (run_vgg16.py)
    participant D as AXI CDMA
    participant N as NMC cluster
    A->>A: JPEG → preprocess → INT8 input
    loop 13 conv layers
        loop rounds of the tiling plan
            A->>D: IF / weight tiles DDR → bank SRAM (bursts)
            A->>N: descriptors, UNIT_MASK, CONV_START
            Note over A: ARM prepares the next round's tiles meanwhile
            N-->>A: IRQ (CONV_DONE)
            A->>N: requant params, PP descriptor, PP_START
            N-->>A: IRQ (PP_DONE)  (pool + requant + ReLU in place)
            D->>A: INT8 output tile bank → DDR
        end
    end
    A->>A: fc6, fc7, fc8 (sparse-aware, exact) → softmax → top-5
```

**Bring-up ladder** (`board_selftest.py --stage <name>`):

| Stage | Checks |
|---|---|
| `ids` | NMC ID, wrapper ID, CONFIG (bank count) |
| `regs` | register write / read-back |
| `sram` | corner words of every bank, random blocks, alias check |
| `soft` | wrapper soft reset clears the register block |
| `milestone` | 6 × 6 IFMap, 3 × 3 kernel → 4 × 4 OFMap in 9 MAC cycles, then 2 × 2 pool + requant + ReLU |
| `layer` | real tiled conv (18 × 18 × 3 → 8) with Cin groups, then post-proc |
| `burst` | NumPy slice (burst) writes / reads through the AXI memory port |

---

## 7. Results

### 7.1 VGG-16 on the PYNQ-Z2

| Item | Value |
|---|---|
| Network | VGG-16 (ImageNet, 1000 classes), INT8 weights / activations |
| Split | 13 conv layers (+ ReLU + max-pool) on the NMC cluster, 3 FC layers on the ARM |
| Accelerator clock | 71.43 MHz |
| Banks / PEs | 4 / 64 |
| End-to-end time | **≈ 10.5 s per image** (input tensor → logits) |
| Correctness | **bit-exact** with the integer reference (`ref.npz`) on every layer |
| Example | `ball.jpg` → top-1 *baseball* |

<!-- IMAGE (required): docs/images/board_run_output.png
     Terminal output of run_vgg16.py on the board: per-layer table, timing breakdown,
     "NETWORK RUN PASSED", top-5 predictions. -->
<!-- IMAGE (recommended): docs/images/web_console.png
     The web console after a run: uploaded image, top-5 bars and metric tiles. -->
<!-- IMAGE (optional): docs/images/board_setup.jpg
     Photo of the PYNQ-Z2 setup (board, Ethernet, laptop). -->

### 7.2 Simulation milestones

| Test | Result |
|---|---|
| Milestone 1: 4 × 4 tile, 3 × 3 kernel | 16 correct outputs in **9 compute cycles**, 100 % PE activity |
| Whole layer on one unit vs NumPy (incl. Cin groups, stride 2, edge tiles, host noise) | bit-exact |
| Tiled layer across 4 banks (spatial + kernel policies) | bit-exact |
| Post-processing (pool / requant / ReLU, all banks) | bit-exact |
| VGG-16 CONV1-1 on a real image through the RTL cluster | bit-exact |

<!-- IMAGE (optional): docs/images/milestone1_waveform.png
     GTKWave capture of milestone1_tb (sim/waveform/milestone1_wave.vcd) showing the 9 MAC cycles. -->

---

## 8. Getting started

### 8.1 Requirements

| For | Needs |
|---|---|
| RTL simulation | [Icarus Verilog](https://steveicarus.github.io/iverilog/) ≥ 11 (`-g2012`), optionally GTKWave |
| Golden models / PC tools | Python ≥ 3.8, NumPy, Pillow |
| FP32 comparison (optional) | PyTorch + torchvision (`classify_pc.py --fp32`) |
| FPGA rebuild | Vivado 2025.2 (or compatible), PYNQ-Z2 board files |
| Board | PYNQ-Z2 with a PYNQ image (Python 3, `pynq`, NumPy, Pillow), network access for the web console |

```bash
# Ubuntu / Debian
sudo apt install iverilog gtkwave
pip install numpy pillow
```

```bash
git clone https://github.com/Maanas-Khatokar-N/nmc-ai-accelerator.git
cd nmc-ai-accelerator
mkdir -p sim/build sim/data sim/waveform      # simulation output folders (git-ignored)
```

### 8.2 Run a testbench

Every testbench compiles against the whole RTL tree:

```bash
iverilog -g2012 -o sim/build/milestone1.vvp tb/integration/milestone1_tb.v $(find rtl -name '*.v')
vvp sim/build/milestone1.vvp
```

```text
PASS  noise=1 | 16/16 outputs checked | MAC cycles=9 (contiguous), stalls=0
MILESTONE 1 PASSED: 4x4 tile, 3x3 kernel -> 16 correct outputs in 9 compute cycles
```

Swap in any file from `tb/unit/` or `tb/integration/` the same way. Exceptions that use a reference model:

```bash
iverilog -g2012 -o sim/build/rf_equiv.vvp tb/unit/register_file_equiv_tb.v tb/unit/register_file_ref.v rtl/regfile/register_file.v
vvp sim/build/rf_equiv.vvp
```

Run all unit tests in one go:

```bash
for t in tb/unit/*_tb.v; do
  n=$(basename $t .v)
  iverilog -g2012 -o sim/build/$n.vvp $t tb/unit/register_file_ref.v $(find rtl -name '*.v') && \
  echo -n "$n: " && vvp sim/build/$n.vvp | grep -v finish | tail -1
done
```

### 8.3 Golden-model regressions

These scripts generate random layers, run the RTL with Icarus and compare against NumPy bit-for-bit:

```bash
python3 scripts/layer_golden.py              # whole conv layers on one NMC unit (all cases, with/without host noise)
python3 scripts/layer_golden.py --quick      # first 3 cases
python3 scripts/layer_golden.py --cg 2       # force Cin groups of ≤ 2 channels (exercises psum reload)

python3 scripts/tiled_layer_golden.py --small                                   # 4-bank cluster, all policies
python3 scripts/tiled_layer_golden.py --layer 1-1 --n-if 4 --tk 16 --rounds 2   # real CONV1-1 tiling, first 2 rounds

python3 scripts/postproc_golden.py           # post-processing unit
python3 scripts/cluster_pp_golden.py         # post-processing on every bank

python3 scripts/run_vgg16_conv1_1.py --image path/to/image.jpg   # VGG-16 CONV1-1 on a real image, through RTL
```

### 8.4 Run the network on a PC (no board)

```bash
# Integer model (what the board must reproduce), optional FP32 comparison
python3 fpga/scripts/classify_pc.py --model fpga/board/models/vgg16 \
        --image cat.jpg --classes fpga/board/models/vgg16/classes.txt

# Full host flow against a software model of the cluster, checked layer by layer
python3 fpga/board/run_vgg16.py --sim --model fpga/board/models/synth --ref fpga/board/models/synth/ref.npz
python3 fpga/board/run_vgg16.py --sim --model fpga/board/models/vgg16 --ref fpga/board/models/vgg16/ref.npz
```

`classify_pc.py --save-ref` writes `ref_<image>.npz` and `input_q_<image>.npy` for any image, so the board run can be checked bit-exactly on that image too.

### 8.5 Run on the PYNQ-Z2

1. Copy the whole `fpga/board/` folder to the board (it contains `nmc.bit` + `nmc.hwh`, the drivers and the models).
2. In a Jupyter terminal or over SSH, inside that folder:

```bash
# bring-up checks (each stage prints PASS / FAIL)
sudo -E python3 board_selftest.py --bit nmc.bit

# classify images (model loaded once for all images)
sudo -E python3 run_vgg16.py --bit nmc.bit --banks 4 --model models/vgg16 \
     --classes models/vgg16/classes.txt --cdma-base 0x7E200000 --mhz 71.43 \
     --image ball.jpg

# layer-by-layer bit-exact check against the stored reference
sudo -E python3 run_vgg16.py --bit nmc.bit --model models/vgg16 --ref models/vgg16/ref.npz --mhz 71.43
```

Useful options: `--host-pp` (post-processing on the ARM instead of on chip), `--mmio` (no CDMA), `--no-perf`, `--json out.json`. The first run writes transposed FC weights next to the model (one time only).

> **Note:** keep `--mhz` at or below the frequency in `fpga/vivado/reports/summary.md`.

### 8.6 Web console

```bash
cd fpga/board/web
python3 server.py              # with "demo": true in config.json: UI only, no board commands
sudo python3 server.py         # on the board, "demo": false
```

Open `http://<board-ip>:8080`, upload an image and press **Run on accelerator**. The console runs `bringup_cmd` once, then `run_cmd` per image, and shows the top-5 predictions, metric tiles (inference time, GOPS, NMC cycles, DMA / post-proc / FC time) and the full console log. See [`fpga/board/web/README.md`](fpga/board/web/README.md) for `config.json`.

### 8.7 Regenerate Vivado reports

With the implemented design open in Vivado:

```tcl
open_run impl_1
source <repo>/fpga/vivado/scripts/generate_reports.tcl     ;# writes fpga/vivado/reports/*
source <repo>/fpga/vivado/scripts/timing_endpoints.tcl     ;# failing endpoints grouped by register
```

---

## 9. Verification

Every block has a self-checking testbench, and every integration level is compared bit-exactly with a NumPy model. Integration tests can inject random **host traffic ("noise")** on the core port to exercise conflict resolution and retry paths.

| Level | Testbench | What it covers |
|---|---|---|
| Memory | `sram_macro_tb`, `sram_bank_tb` | read latency, interleaving, 8-macro-per-cycle reads (Eq. 1), host-vs-NMC conflicts |
| Register files | `register_file_tb`, `register_file_pp_tb`, `register_file_equiv_tb`, `register_file_nov_tb`, `psum_rf_pp_tb` | D/V bits, ping-pong halves, randomized equivalence against a reference model |
| PE | `pe_array_tb` | broadcast MAC, masking, psum load, clear, per-PE weight mode |
| Control | `access_controller_tb`, `store_reload_generator_tb`, `perf_counters_tb` | grants, access window, psum reload, partial / unaligned tiles |
| Host interface | `nmc_regs_tb`, `nmc_axi_wrapper_tb` | register map, start rules, W1C IRQ, 48-bit counters, AXI bursts, RMW strobes, SLVERR |
| NMC unit | `milestone1_tb`, `address_generator_tb`, `rf_pe_integration_tb`, `layer_golden_tb` | end-to-end layers on one unit |
| Cluster | `cluster_tb`, `postproc_tb`, `cluster_pp_tb`, `nmc_regs_cluster_tb` | 4-bank tiled layers, post-proc, control only through the register bus |
| Board | `board_selftest.py`, `run_vgg16.py --ref` | the same checks on silicon, whole VGG-16 per layer |

---

## 10. Design parameters

| Parameter | Default | Where | Meaning |
|---|---|---|---|
| `NUM_BANKS` | 4 | `nmc_top`, wrapper | banks / NMC units / post-proc units |
| `NUM_MACROS` | 8 | bank, unit | macros per bank (NMC bandwidth multiplier) |
| `DEPTH_PER_MACRO` | 4096 | bank | 32-bit words per macro (16 KB) |
| `ADDR_WIDTH` | 17 | unit, cluster | word address width inside a bank |
| `DIM_WIDTH` | 16 | unit, cluster | width of descriptor dimensions |
| `PE_ROWS × PE_COLS` | 4 × 4 | unit | PE grid |
| `DATA_WIDTH` / `ACC_WIDTH` | 8 / 32 | PE | operand / accumulator width |
| `RF_AW` | 8 | unit | RF address width (256 entries per half) |
| `IF_PP`, `W_PP` | 1 | unit, cluster | ping-pong IFMap RF / weight + psum RF |
| `WIN_ALLOW`, `WIN_BLOCK` | 16, 0 | unit | access window (0 = always open) |
| `CNT_W` | 48 | perf counters | counter width |
| `PP_BANKS` | all | wrapper | bit *b* = 1: bank *b* has a post-proc unit |
| `WEIGHT_BROADCAST` | 1 | `pe_array` | 1 = one shared weight, 0 = one weight per PE |

---

## 11. Reference

The architecture is based on:

> **A Scalable All-Digital Near-Memory Computing Architecture for Edge AIoT Applications**
> *IEEE Access*, 2025.

---
