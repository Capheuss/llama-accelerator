# soc/hls/gemv_v4/A16Q4/

**v4 (#125):** v3's A16Q4 core (below) with the v4 engine (`../engine/`): the core takes its weights from the
engine's weight reader (a FIFO fed by a second AXI master, `m_axi_gmemw`) and hands its results to the
engine's sink. Same register map and results as v3; `HLS_CFLAGS=-DSOC_GEMV_KV8=1` builds the A8 KV cache.
Bitstreams `llama_accel_v4_A16Q4`, `llama_accel_v4_A16Q4_kv8` (#125, a 4,096-beat weight FIFO) and
`llama_accel_v4_A16Q4_kv8_wq1024` (#128, 1,024 beats, the default since and the submitted build), built with `SOC_MASTER_PORTS="0 1"`
(gmem on HP0, gmemw on HP1) and `SOC_DIRECT_HP=1`. v3 stays in `soc/hls/gemv_v3/` as graded.
Results, timing and the board runs: `../engine/README.md`, "v4 results". On the board with gen-L2nm-ow8
(MRD, `benchmark.py`, mean of 3): **1,331.0 tok/s** (A16), **1,377.9 tok/s** (A8 KV), against v3's 1,220.73.
The sections below are v3's history of this core.
GEMV accelerator v3, **A16Q4 design** (#81): Q4_0 weights x A16 activations, exact fixed-point
accumulation, no floating point. Its own core and bitstream (`llama_accel_v3_A16Q4.*`); the Q8 design
goes in `../A16Q8/` (or `../A8Q8/` if its multipliers don't fit).

- **Numerics:** each block term `dot x weight significand x 2^(weight exponent + activation exponent)`
  is an exact integer in units of 2^-56, summed in a 112-bit accumulator (|sum| < 2^111 at 160 blocks)
  and rounded once to FP32, round to nearest even. Bit exact with `soc_gemv_row_exact_a16()`
  ([soc/golden/](../../../golden/)) whatever the summation order. An Inf/NaN weight scale or an
  activation exponent outside -32 .. 8 gives the quiet NaN for that row and vector.
- **Records:** Q4_0 weights in ggml's nibble order (`SOC_Q4_0_RECORD_BYTES`); A16 activations
  (`SOC_A16_RECORD_BYTES`). Both are specified in INTERFACE.md 11.3 (constants in `soc/golden/gemv_exact.h`).
- **Purpose-built** (#81, 2026-11-19): only accel-lm-5M and tiny-lm-8M run on v3, so the limits are theirs,
  from `soc/golden/soc_accel_v3.h`: 768 columns (24 blocks), 4,096 rows, **one vector per job**
  (`benchmark.py` grades decode tok/s and sends one request at a time). v2 stays the general core. The
  code keeps `NVEC` general: a larger `SOC_V3_MAX_VECS` rebuilds as is.
- **Interface:** the standalone GEMV job keeps v2's signature, so the register map is
  `soc_accel_regs.h`'s (`check_regs.c` checks it after every synthesis). Identity, records and job checks
  are `soc/golden/soc_accel_v3.h`'s: `HW_VERSION` 2.0, `HW_CAPS` design code 1 (A16Q4), no XLATE, no NACC.

## Structure

v2's dataflow shape, one 128-bit beat per cycle, the weights read once for all `vecs` (1 .. 8) vectors:

| Stage | What |
| --- | --- |
| `load_activation` | the vecs A16 records into local memory: block exponents, and each block's 32 int16 values in 4 banks |
| `read_weights` | the weight span from DDR; scale beats and value beats split |
| `expand_scales` | one decoded FP16 weight scale per block (significand, exponent, sign, Inf/NaN) |
| `mac` | one Q4_0 block (one value beat) per cycle; per vector the 32-element dot product, times the weight significand, shifted into the row's 109-bit accumulator (|sum| < 2^108 at 24 blocks) |
| `finish` | per row, one vector per cycle: round to FP32, with a single exit (see below) |
| `write_results` | v2's: 256 rows of every vector on chip, then one burst per vector |

**No multipliers in the dot product.** With the nibble's bits u0..u3, `nibble - 8 = u0 + 2 u1 + 4 u2 -
8 (1 - u3)`, so each vector's dot product is four gated 32-input adder trees combined by shifts. Written
as 256 fabric multipliers per cycle (32 per vector x 8 vectors), HLS estimated 107k LUTs, 151% of the
ZU3EG; as adder trees the core is 32.6k post-route. The only DSPs are the 8 dot x significand products
and the AXI and address logic.

**An RTL-only bug, found in co-simulation (2026-11-19).** The first one-vector build passed C simulation
but its RTL returned 0 for every row after a row whose sum was exactly 0 (the edge cases and the
subnormal-scale sweep start with a zero scale). Bisected: the MAC and accumulator matched C bit for bit
(raw accumulator output), the rounder was right at every magnitude on its own, and the 8-vector build
was fine. The trigger was `to_f32`'s early returns (`return 0` for a zero sum, and the NaN one) inside
the pipelined `finish` loop; with `NVEC = 1` and the NaN flags in a 1-bit `ap_uint<NVEC>`, HLS built a
latch out of the zero path. `to_f32` now computes the rounded value unconditionally and picks NaN,
zero or the value in one final select; that alone fixes the RTL (a reproducer with the 1-bit flags kept
passes the sweep), and the flags are a `bool` array as well. The `debug` and `sweep` testbench modes
cover it in every co-simulation: the sweep moves the accumulator's leading bit through every position,
with ties, and puts zero rows and NaN rows between ordinary ones. Lesson for A16Q8: no early returns in
pipelined helpers; one exit and selects.

## Running

```sh
make -C soc/hls/gemv_v4/A16Q4            # C simulation, full set plus every Q4_0 x A16 file in soc/golden/vectors-a16/
make -C soc/hls/gemv_v4/A16Q4 quick      # the co-simulation set, in C
make -C soc/hls/gemv_v4/A16Q4 hls        # Vitis HLS: csim, synthesis, co-simulation, IP export
HLS_STEPS="csynth export" HLS_EXPORT_FLOW=impl vitis_hls -f soc/hls/gemv_v4/A16Q4/run_hls.tcl   # plus OOC place and route
make -C soc/tests/accel check CORE=A16Q4 GEMV=$PWD/soc/hls/gemv_v4/A16Q4 VECTORS=<A16 vector dir>
```

The vectors come from `make -C soc/golden a16-vectors` (see [soc/golden/README.md](../../../golden/README.md)).

The v4 bitstreams (`llama_accel_v4_A16Q4.*`; with `HLS_CFLAGS=-DSOC_GEMV_KV8=1` and
`SOC_NAME=llama_accel_v4_A16Q4_kv8_wq1024`, the A8 KV build that is submitted; the weight FIFO is 1,024 beats by
default, `-DSOC_GEMV_WQ_DEPTH=4096` rebuilds #125's `llama_accel_v4_A16Q4_kv8`):

```sh
S=$PWD/soc/work   # from the repository root
SOC_HLS_TCL=soc/hls/gemv_v4/A16Q4/run_hls.tcl HLS_STEPS="csynth export" HLS_OUT=$S/hls-gemv-v4-A16Q4 [HLS_CFLAGS=-DSOC_GEMV_KV8=1] \
SOC_IP_REPO=$S/hls-gemv-v4-A16Q4/soc_gemv/solution1/impl/ip SOC_MASTER_PORTS="0 1" SOC_DIRECT_HP=1 SOC_PL_MHZ=250 \
SOC_NAME=llama_accel_v4_A16Q4 SOC_BUILD=$S/build-gemv_v4_A16Q4 SOC_OVERLAY=soc/overlay soc/vivado/build.sh
```

The A16 build misses timing by 76 ps as is; `../engine/README.md` has the re-placement that closes it.

## Results (2026-11-18 and 19)

### With the whole-model engine (the committed bitstream), 2026-11-19

From `eaae16620` (clean tree): co-simulation passed all 5 standalone sets; 250 MHz, WNS +0.210 ns, WHS
+0.016 ns; 24,338 LUTs, 104 DSPs, 61 BRAM tiles; `HW_CAPS 0x00180122` (ENGINE). On the board [M, MRD
mode]: the standalone job 1,089 jobs bit exact at the same rates; the token job on 234 tokens bit exact
(`../engine/README.md`). Logs: `logs/board-A16Q4-engine/`.

### Shared GEMV datapath (the engine's GEMVs and the standalone job on one `run_rows`), 2026-11-19

From `42bbef1f2` (clean tree, a worktree), before the token job was wired in: co-simulation passed all 5
sets; 250 MHz, WNS +0.098 ns, WHS +0.011 ns; 11,218 LUTs, 32 DSPs, 9.5 BRAM tiles; bit sha256
`4f760164…` (scratch build, not committed). **On the board** [M, MRD mode, PL clock 249.998 MHz]:
1,089 jobs, 0 failed, the same rates as the build below (q/k/v/o 15.3 us, output 198.1 us, 4,096 x 768
3.75 GB/s): sharing the datapath changed nothing for the standalone job. Logs: `logs/board-A16Q4-shared/`.
The margin is thinner than the build below (+0.324 ns), from the X32 and on-chip sink paths.

### Purpose-built build (one vector, 768 columns), 2026-11-19

**On the board** [M, 2026-11-19, MRD mode (CPU 0 only, 300 MHz), PL clock 249.998 MHz]: the committed
`soc/overlay/llama_accel_v3_A16Q4.bit` (sha256 `3a4f8aad…`, from `683dfebad`, clean tree; WNS +0.324 ns,
WHS +0.012 ns; 11,236 LUTs, 32 DSPs, 9.5 BRAM tiles in the full design) through
`soc/tests/accel/accel_board_test.sh`, `accel_test --core A16Q4 --repeat 3 --cached --vectors`: **1,089
jobs, 0 failed, 0 skipped**. Probe `HW_VERSION 0x00020000`, `HW_CAPS 0x00180120` (A16Q4, 1 vector, 24
blocks); the Inf/NaN weight-scale and bad-exponent cases give `0x7fc00000` where the golden model does;
the 132 Q4_0 x A16 files as 510 single-vector jobs; v3 refuses what v2 takes; 500 back-to-back jobs.
Logs: `logs/board-A16Q4-pb/`. Rates are the 8-vector build's: q/k/v/o 15.3 us (3.31 GB/s), down 35.7 us
(3.49 GB/s), output 198.1 us (3.64 GB/s), 4,096 x 768 471.6 us (3.75 GB/s).

On LRC [M]:
- **C simulation** (`logs/hls-A16Q4-csim-*.log`): 581 jobs bit exact, every prompt-phase vector file run one
  vector per job; the 164-job rounding sweep and the debug set.
- **`accel_test`** against the kernel in C simulation (`logs/accel-nan-cases-*.log`): with the prompt
  vectors 277 jobs, including the new Inf/NaN weight-scale and bad-exponent cases; the v3 limits refuse
  what v2 takes (896 columns, 2^24 - 1 rows, 8 vectors).
- **Co-simulation** (`logs/hls-A16Q4-v3limits-cosim-impl-*.log`): quick (50 jobs), debug (6), sweep (164,
  412k cycles), perf288 974 cycles, perf768 2,062 cycles: unchanged rate, one beat per cycle.
- **Out-of-context place and route at 250 MHz:** against the 8-vector, 5,120-column build below:

| | 8 vectors, 5,120 columns | 1 vector, 768 columns |
| --- | ---: | ---: |
| LUTs | 32,628 (46.2%) | 10,263 (14.6%) |
| Registers | 24,973 | 9,781 (6.9%) |
| DSPs | 41 | 32 (8.9%) |
| BRAM tiles | 74 | 9.5 (4.4%) |
| WNS / WHS | +0.084 / +0.023 ns | +0.340 / +0.014 ns |

### First build (8 vectors, 5,120 columns), 2026-11-18 and 19

**On the board** [M, 2026-11-19, MRD mode (CPU 0 only, 300 MHz), PL clock 249.998 MHz]: the test build
below through `soc/tests/accel/accel_board_test.sh` (grader order), `accel_test --core A16Q4 --repeat 3
--cached --vectors` with the 132 Q4_0 x A16 files: **753 jobs, 0 failed, 0 skipped**. Every result bit
exact against the exact golden model; nothing written outside the results; the probe read
`HW_VERSION 0x00020000`, `HW_CAPS 0x00a00820` (design A16Q4, 8 vectors, 160 blocks); every error code
and its order, and the next job after each; 500 back-to-back jobs. Logs: `logs/board-A16Q4/`.

Fastest of 3, from the `AP_START` write to `AP_CTRL` reading finished. GB/s is the weight read rate:

| Matrix | rows x cols | 1 vector | 8 vectors |
| --- | --- | ---: | ---: |
| accel-lm-5M q/k/v/o | 288 x 288 | 15.3 us (3.31 GB/s) | 24.1 us (2.11 GB/s) |
| accel-lm-5M q+k+v (stacked) | 864 x 288 | 43.4 us (3.51 GB/s) | 58.2 us (2.61 GB/s) |
| accel-lm-5M gate/up | 768 x 288 | 39.2 us (3.45 GB/s) | 52.0 us (2.60 GB/s) |
| accel-lm-5M gate+up (stacked) | 1,536 x 288 | 76.1 us (3.55 GB/s) | 97.5 us (2.77 GB/s) |
| accel-lm-5M down | 288 x 768 | 35.7 us (3.49 GB/s) | 43.3 us (2.88 GB/s) |
| accel-lm-5M output | 4,096 x 288 | 198.2 us (3.64 GB/s) | 249.9 us (2.89 GB/s) |
| Model M output | 65,536 x 896 | 8.88 ms (3.78 GB/s) | 9.65 ms at 7 (3.48 GB/s) |

Large matrices read at 3.78 GB/s, 98% of #16's 3.84 GB/s ceiling, as v2 (3.81). With half the bytes per
row, the same matrix takes about half the time: model M's output 8.88 ms against v2's 16.53 ms with one
vector (1.86x), 9.65 against 17.27 ms with 7 (1.79x). accel-lm-5M's small matrices run at 3.3 to 3.6
GB/s single-vector: per-job start-up (the activation load and pipeline fill, about 2 us) is a larger
share of a 15 to 40 us job. With 8 vectors they lose more (2.1 to 2.9 GB/s), most likely from the
activation load (8 records of 592 bytes before the weights start) and the 8 result bursts per chunk;
`finish` (8 cycles per row) fits within a 288-column row's 11 beats. Not yet measured apart. At [E]
one decode token of accel-lm-5M (3 layers of q, k, v, o, gate, up, down, then output, single-vector
jobs) is about 0.72 ms of GEMV.

The rest, on LRC:

- **C simulation** [M, `logs/hls-A16Q4-csim-*.log`]: 209 jobs bit exact, among them every Q4_0 x A16
  file of `soc/golden/vectors-a16/` (132 matrices of accel-lm-5M-QAT-Q4_0, 3 prompts, prompt and decode)
  with their stored exact results; edge cases (every FP16 subnormal weight scale, exponent extremes,
  the accumulator bound with every block -8 x -32768, exact cancellation to +0, NaN from either side);
  every error code and its order; nothing written outside the results.
- **`accel_test`** against the kernel in C simulation [M, `logs/accel-A16Q4-kernel-*.log`]: 194 jobs each
  with decode and prompt vectors, the probe checking `HW_VERSION`/`HW_CAPS` field by field.
- **Co-simulation** [M, `logs/hls-A16Q4-cosim-impl-*.log`]: the quick set (52 jobs) and the perf runs pass.
  64-row jobs: 288 columns 974 cycles, 768 columns 2,062 cycles (1,728 weight beats plus a 195-beat
  activation load: about one beat per cycle in steady state), 288 columns with 8 vectors 1,598 cycles.
- **Out-of-context place and route at 250 MHz** [M, same log]: 32,628 LUTs (46.2%), 24,973 FFs, 41 DSPs
  (11.4%), 74 BRAM tiles (34.3%); WNS +0.084 ns, WHS +0.023 ns. v2 for comparison: 22,515 LUTs, 239
  DSPs, 26 BRAM tiles, WNS +0.190 ns. Most of the BRAM is the 8 vectors' activation banks.
- **Bitstream** [M, `logs/vivado-llama_accel_v3_A16Q4-20261118-213050.log`]: the full design (block design,
  HP1 direct, 250 MHz) from `a5cdc307f` plus this directory's uncommitted files: timing met, WNS
  +0.150 ns, WHS +0.017 ns; 33,696 LUTs (47.8%), 25,947 registers (18.4%), 74 BRAM tiles (34.3%), 41 DSPs.
  `llama_accel_v3_A16Q4.bit` sha256 `99b66b0a…`, `.hwh` `79a482b8…`, in
  `/misc/scratch/crodolph/soc-design/build-gemv_v3_A16Q4/out/` (a test build; the committed one comes
  from a clean tree).
- **Rate** [E]: at one beat per cycle the core asks for 4 GB/s, above #16's 3.84 GB/s DDR ceiling, so it
  is DDR-bound like v2. A Q4_0 row is about half a Q8_0 row's bytes (176 against 320 at 288 columns), so
  each matrix should take about 55% of v2's time. The board test measures it.
