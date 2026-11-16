# soc/hls/gemv/

GEMV accelerator v1 in Vitis HLS 2022.2 (issue #12). It implements the job interface of
[INTERFACE.md](../../docs/INTERFACE.md): AXI-Lite registers generated from the `soc_gemv()`
signature, and one 128-bit `m_axi` port for weights, activations and results. A job carries 1 to
`SOC_ACCEL_MAX_VECS` (8) activation vectors and reads the weights once for all of them. Results are bit
exact with the golden model `soc_gemv_hw_job()` ([golden/](../../golden/)).

| File | Contents |
| --- | --- |
| `soc_gemv.h` | Top-level signature (fixes the register map) and the job checks of INTERFACE.md section 7 |
| `soc_gemv.cpp` | The kernel |
| `tb_soc_gemv.cpp` | Testbench: model shapes at 1 to 8 vectors, Lab 2 edge cases, error codes, real-model vector files |
| `run_hls.tcl` | C simulation, synthesis, co-simulation and IP export from the command line |
| `Makefile` | `make csim` / `make quick`: the same testbench with g++, in seconds; `make hls` runs `run_hls.tcl` |

## Kernel

One job computes `rows` dot products against each of `vecs` activation records:

1. Check the job in the spec's order 1, 2, 3, 6, 4, 5 (section 7), write `HW_VERSION` and `HW_CAPS`,
   and stop on an error or a probe job (`ROWS = 0`). Nothing touches memory before the checks pass.
   `HW_CAPS` is `SOC_GEMV_CAPS`: no XLATE, `log2(NACC)`, `max_vecs` = 8, `max_blocks` = 160.
2. Load the `vecs` activation records into local memory, one bank per vector: values as 128-bit
   beats, scales decoded to FP32. Up to 8 x 340 beats, at one beat per cycle.
3. Dataflow over the weight span, one beat per cycle. The weights are read once, whatever `vecs` is:
   - `read_weights`: one sequential read of `rows * RB` bytes, scale beats split from value beats.
   - `expand_scales`: one FP32 weight scale per block.
   - `mac`: every weight beat meets all 8 vectors in the same cycle, 16 int8 products each, one block
     every 2 beats, `SOC_ACCEL_NACC` accumulators per vector. The lanes always run; with `vecs`
     below 8 the unused ones are dropped in `combine`.
   - `combine`: the pairwise tree, one tree shared by the vectors. Per row it reads `min(nb, NACC)`
     lane groups (one accumulator of every vector each), then runs the tree once per vector, one per
     cycle: `min(nb, NACC) + vecs` cycles per row, at most 16. That is within the row's `RB / 16`
     beats from 256 columns up; below that (TinyStories' 64 columns, 5 beats per row) it is
     slower than the weight stream when `vecs` is large, which only matters for those tiny matrices.
   - `write_results`: gathers 4 rows of every vector, then writes one beat into each vector's result
     array (array `v` at `RES_ADDR + v * SOC_ACCEL_RESULT_BYTES(rows)`, section 3.4). The bytes past
     `4 * rows` in an array's last beat are written as 0.

FP16 scales are decoded by bit inspection, never through a half-to-float core. Subnormals are
`mantissa x 2^-24`, built directly from the leading one's position: no int-to-float converter or
multiplier. `config_compile -unsafe_math_optimizations=false` and `-ffp-contract=off` keep the FP
order as written. `SOC_ACCEL_NACC`, `SOC_ACCEL_MAX_COLS` and `SOC_ACCEL_MAX_VECS` come from `soc_accel_regs.h`; no
literal copies, and FIFO depths that depend on them (`scale_s` holds one row's scale beats,
`MAX_SBEATS + 4`) are derived from them.

## Running

```sh
make -C soc/hls/gemv csim VECTORS=/misc/scratch/$USER/soc-vectors    # g++, seconds
vitis_hls -f soc/hls/gemv/run_hls.tcl                                 # all steps, project in /misc/scratch/$USER/soc-design/hls-gemv
HLS_STEPS="csim csynth" HLS_VECTORS=/misc/scratch/$USER/soc-vectors vitis_hls -f soc/hls/gemv/run_hls.tcl
```

Co-simulation uses the testbench's `quick` set (all checks, rows scaled down, 1 to 8 vectors) and four
64-row jobs for cycles per row: 64, 896 and 4,864 columns with one vector, and 896 columns with 8.

The testbench compares every result of every vector bit for bit with `soc_gemv_hw_job()`, and checks
that no byte outside the result area changed, including the activations and weights it read. Its first
argument is `quick` or `perf64` / `perf896` / `perf4864` / `perf896v8`; anything else is taken as a
vector file, so a mistyped mode fails.

## Results

Vitis HLS 2022.2 and Vivado 2022.2, `xczu3eg-sbva484-1-e`, 10 ns, `SOC_ACCEL_NACC` 8,
`SOC_ACCEL_MAX_COLS` 5,120, `SOC_ACCEL_MAX_VECS` 8. Measured 2026-11-14 [M] at commit `b9bf2210f`;
log `/misc/scratch/akm4397/logs/issue12-vecs-build.log` (HLS and Vivado in one).

| Check | Result |
| --- | --- |
| C simulation, g++ (full set + 24 real-model vector files) | 124 jobs, 0 failures, bit exact |
| C simulation, Vitis HLS (full set) | 100 jobs, 0 failures, bit exact |
| C/RTL co-simulation, `quick` set (Verilog, XSIM) | 67 jobs, 0 failures, bit exact |
| Co-simulation, the four `perf` jobs | pass |
| Generated `xsoc_gemv_hw.h` vs `soc_accel_regs.h` | identical offsets, `VECS` at 0x58 (`check_regs.c`) |
| Scripted Vivado flow (#7), `soc/vivado/build.sh` at 100 MHz | bitstream built; WNS +2.586 ns, WHS +0.003 ns, TPWS 0: met |
| Address map | `s_axi_control` at `0xA000_0000`, 64 KiB; `m_axi_gmem` on HP0, DDR low, 2 GB |

Post-route utilization (Vivado), with the HLS estimate for comparison:

| Resource | Post-route | Share | HLS estimate |
| --- | ---: | ---: | ---: |
| CLB LUTs | 18,176 (14,624 logic, 3,552 memory) | 25.8% | 40,565 |
| CLB registers | 21,186 | 15.0% | 31,282 |
| Block RAM tiles | 25.5 | 11.8% | 65 BRAM_18K |
| DSPs | 239 | 66.4% | 193 |

The one-vector kernel (`9102e79df`) used 53 DSPs and 9,015 LUTs. DSPs are now the scarce resource, since
the MAC stage is replicated 8 times. A second HP port (#24) doubling the lanes would not fit as is;
moving the int8 products to LUTs (`BIND_OP ... impl=fabric`) is the first thing to try. Vitis HLS estimates 9.47 ns for the
`read_weights` call chain, as it did for v1; Vivado met 10 ns with 2.6 ns to spare.

Cycles per job from co-simulation, 64 rows. The co-simulation memory answers at once, so DDR latency
and bandwidth are not in these numbers; #16 measures those on the board.

| cols | vecs | Beats per row (`RB / 16`) | Cycles, 64-row job | Cycles per row, incl. fixed cost |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 5 | 526 | 8.2 |
| 896 | 1 | 60 | 4,094 | 64.0 |
| 896 | 8 | 60 | 4,542 | 71.0 |
| 4,864 | 1 | 323 | 21,198 | 331.2 |

Eight vectors cost 11% more than one, not 8 times. The extra 448 cycles are mostly the activation
load of 7 more records (7 x 60 = 420 beats, before the row stream starts); the extra result writes
overlap with the row stream. The row rate stays one 128-bit beat per
cycle at every shape, so the weight read sets the speed, and a prefill job of 8 tokens does 8 times
the MACs per weight byte of a decode job.

## #75 experiment switches

Compile-time, in `soc_gemv.h`; left unset they build v1 exactly (the `dev` IP, #73's bitstream):

| Switch | Values |
| --- | --- |
| `SOC_GEMV_RES_MODE` | `0` v1 writer: one beat into each vector's array every 4 rows, a single-beat write each. `1` coalesced: the same layout, `SOC_GEMV_CR_BEATS` (64) beats of every vector collected on chip, then one burst per vector. `2` **experimental, not INTERFACE.md**: results interleaved, (row r, vector v) at float `r * vecs + v`, one sequential stream; `HW_CAPS` bit 5 is set |
| `SOC_GEMV_RD_OUTSTANDING` | `num_read_outstanding` (v1: 8) |

They reach the kernel and the testbench as `HLS_DEFS` (`run_hls.tcl`) or `GEMV_DEFS` (this Makefile
and `soc/tests/accel`'s host stub). The board `accel_test` needs nothing: it reads bit 5 from the probe
and checks either layout. The #75 builds, for example the 250 MHz GEMV on HP1 with coalesced writes:

```sh
S=/misc/scratch/$USER/soc-design
HLS_CLOCK_NS=4 HLS_DEFS="-DSOC_GEMV_RES_MODE=1" HLS_STEPS="csynth export" HLS_OUT=$S/hls-gemv_250_hp1d_m1 \
SOC_HLS_TCL=soc/hls/gemv/run_hls.tcl SOC_IP_REPO=$S/hls-gemv_250_hp1d_m1/soc_gemv/solution1/impl/ip \
SOC_MASTER_PORTS=1 SOC_DIRECT_HP=1 SOC_PL_MHZ=250 SOC_NAME=gemv_250_hp1d_m1 SOC_BUILD=$S/build-gemv_250_hp1d_m1 \
SOC_OVERLAY=$S/gemv-bits soc/vivado/build.sh
```

Board results of every variant (MRD, #18's 618 jobs, all bit-exact) are in #75.

