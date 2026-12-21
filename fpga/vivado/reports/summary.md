# Implementation summary

- Design: impl_1   Part: xc7z020clg400-1   Vivado: 2025.2
- Generated: 2026-12-21 12:34

## Timing

| WNS (ns) | TNS (ns) | WHS (ns) | THS (ns) |
|---:|---:|---:|---:|
| 1.554 | 0.000 | 0.016 | 0.000 |

| Clock            |     Period    |      Freq      | Worst slack   | Fmax (est.)    |
|------------------|--------------:|---------------:|--------------:|---------------:|
| clk_fpga_0       |   14.000 ns |    71.43 MHz |    1.554 ns |     80.3 MHz |

Fmax (est.) = 1 / (period - worst setup slack); a rough guide, re-run implementation to confirm.

## Resources

| Resource           |     Used | Available |  Util %  |
|--------------------|---------:|----------:|---------:|
| LUT                |    34906 |     53200 |  65.61 % |
|   LUT as logic     |    29781 |     53200 |  55.98 % |
|   LUT as memory    |     5125 |     17400 |  29.45 % |
| Flip-flops         |    22402 |    106400 |  21.05 % |
| BRAM (36 Kb tiles) |      132 |       140 |  94.29 % |
| DSP48E1            |       72 |       220 |  32.73 % |

## Power (vectorless estimate)

| Total (W) | Dynamic (W) | Static (W) |
|---:|---:|---:|
| 1.620 | 1.468 | 0.152 |
