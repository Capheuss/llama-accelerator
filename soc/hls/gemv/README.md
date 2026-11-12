# soc/hls/gemv/

GEMV accelerator v1 in Vitis HLS 2022.2 (issue #12). It implements the job interface of
[INTERFACE.md](../../docs/INTERFACE.md): AXI-Lite registers generated from the `soc_gemv()`
signature, and one 128-bit `m_axi` port for weights, activation and results. Results are bit exact
with the golden model `soc_gemv_row_hw()` ([golden/](../../golden/)).

| File | Contents |
| --- | --- |
| `soc_gemv.h` | Top-level signature (fixes the register map) and the job checks of INTERFACE.md section 7 |
| `soc_gemv.cpp` | The kernel |
| `tb_soc_gemv.cpp` | Testbench: model shapes, Lab 2 edge cases, error codes, real-model vector files |
| `run_hls.tcl` | C simulation, synthesis, co-simulation and IP export from the command line |
| `Makefile` | `make csim` / `make quick`: the same testbench with g++, in seconds; `make hls` runs `run_hls.tcl` |

## Kernel

One job computes `rows` dot products against one activation record:

1. Check the job (section 7), write `HW_VERSION` and `HW_CAPS`, and stop on an error or a probe job
   (`ROWS = 0`). Nothing touches memory before the checks pass.
2. Load the activation record into local memory: values as 128-bit beats, scales decoded to FP32.
3. Dataflow over the weight span, one beat per cycle:
   - `read_weights`: one sequential read of `rows * RB` bytes, scale beats split from value beats.
   - `expand_scales`: one FP32 weight scale per block.
   - `mac`: 16 int8 products per beat, one block every 2 beats, `SOC_ACCEL_NACC` accumulators.
   - `combine`: the pairwise tree per row. It is its own stage, so it overlaps with the next row.
     It takes one accumulator lane per cycle and only the lanes a row uses, `min(nb, NACC)`
     cycles per row, which is never more than the row's `RB / 16` beats. So it keeps up at every
     shape, including TinyStories' 64 columns (5 beats per row).
   - `write_results`: 4 results per beat.

FP16 scales are decoded by bit inspection, never through a half-to-float core. Subnormals are
`mantissa x 2^-24`, built directly from the leading one's position: no int-to-float converter or
multiplier. `config_compile -unsafe_math_optimizations=false` and `-ffp-contract=off` keep the FP
order as written. `SOC_ACCEL_NACC` and `SOC_ACCEL_MAX_COLS` come from `soc_accel_regs.h`; no
literal copies, and FIFO depths that depend on them (`scale_s` holds one row's scale beats,
`MAX_SBEATS + 4`) are derived from them.

## Running

```sh
make -C soc/hls/gemv csim VECTORS=/misc/scratch/$USER/soc-vectors    # g++, seconds
vitis_hls -f soc/hls/gemv/run_hls.tcl                                 # all steps, project in /misc/scratch/$USER/soc-design/hls-gemv
HLS_STEPS="csim csynth" HLS_VECTORS=/misc/scratch/$USER/soc-vectors vitis_hls -f soc/hls/gemv/run_hls.tcl
```

Co-simulation uses the testbench's `quick` set (all checks, rows scaled down) and three 64-row jobs,
at 64, 896 and 4,864 columns, for cycles per row.

The testbench compares every result bit for bit with `soc_gemv_hw()`, and checks that no other byte
of memory changed, including the activation and weights it read. Its first argument is `quick` or
`perf64` / `perf896` / `perf4864`; anything else is taken as a vector file, so a mistyped mode fails.

## Results

Vitis HLS 2022.2, `xczu3eg-sbva484-1-e`, 10 ns, `SOC_ACCEL_NACC` 8, `SOC_ACCEL_MAX_COLS` 5,120. Measured
2026-11-12 [M]; log `/misc/scratch/akm4397/logs/issue12-hls-review.log`.

| Check | Result |
| --- | --- |
| C simulation (full set + 24 real-model vector files) | 79 jobs, 0 failures, bit exact |
| C/RTL co-simulation, `quick` set (Verilog, XSIM) | 45 jobs, 0 failures, bit exact |
| Co-simulation, `perf64`, `perf896` and `perf4864` | pass |
| Generated `xsoc_gemv_hw.h` vs `soc_accel_regs.h` | identical offsets (`check_regs.c`) |
| IP export | `ip_catalog` zip; not yet tried in Vivado (the scripted flow is #7) |

Synthesis estimates (not post-route): LUT 14,958 (21%), FF 9,047 (6%), DSP 43 (11%), BRAM_18K 20
(4%); estimated Fmax 105.6 MHz. Every loop meets its II target; `MAC` and `COMBINE` run at II = 1.

Cycles per job from co-simulation, 64 rows. The co-simulation memory answers at once, so DDR latency
and bandwidth are not in these numbers; #16 measures those on the board.

| cols | Beats per row (`RB / 16`) | Cycles, 64-row job | Cycles per row, incl. fixed cost |
| ---: | ---: | ---: | ---: |
| 64 | 5 | 522 | 8.2 |
| 896 | 60 | 4,092 | 63.9 |
| 4,864 | 323 | 21,192 | 331.1 |

The fixed cost is mainly the activation load (`RB / 16` beats) plus the pipeline fill, about 200
to 520 cycles; at 64 columns it is most of a 64-row job. The row rate is one 128-bit beat per cycle
at every shape, so the weight read sets the speed.
