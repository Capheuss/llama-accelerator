# soc/hls/gemv_v3/A16Q8/

GEMV accelerator v3, **A16Q8 design** (#81): Q8_0 weights x A16 activations, exact fixed-point
accumulation, no floating point. Its own core and bitstream (`llama_accel_v3_A16Q8.*`), with the shared
whole-model engine (`../engine/`). Everything not stated here is as in `../A16Q4/README.md`.

- **Why A16, not A8** (#81's criterion): one Q8_0 value beat is 16 int8 weights, so the core needs 16
  int8 x int16 products a cycle. That is 16 DSPs, against the 231 the A16Q4 design (engine included)
  leaves free of the ZU3EG's 360. A8 would save DSPs that are not short, and cost accuracy.
- **Numerics:** each block term `dot x weight significand x 2^(weight exponent + activation exponent)`
  is an exact integer in units of 2^-56. |dot| <= 32 x 128 x 32768 = 2^27, so one term < 2^107 and 24
  blocks stay below 2^112: a 113-bit accumulator. Rounded once to FP32 (standalone job) or X32 (the
  engine), bit exact with `soc_gemv_row_exact_a16()` and `soc_eng_forward` ([soc/golden/](../../../golden/)).
- **Records:** Q8_0 weights keep v2's record (INTERFACE.md 3.1: FP16 scales padded to 16 bytes, then the
  int8 values), A16 activations as A16Q4 (INTERFACE.md 11.3). Identity: `HW_CAPS` design code 2.

## Structure

A16Q4's dataflow (`read_weights`, `expand_scales`, `mac`, `finish`, `write_results`), one 128-bit beat per
cycle. The difference is in `mac`: a Q8_0 block is **two** value beats. Each beat's 16 int8 x int16
products go through a balanced adder tree; the first beat's half-dot is held, and on the second the
block's dot product is multiplied by the weight significand, shifted by both exponents and added to the
row's accumulator. `core_embed` reads int8 values in place of nibbles.

A 288-column row is 21 beats (3 scale, 18 value) against Q4_0's 11, so a token streams about 299,000
weight beats: **about 1.2 ms per token at one beat per cycle** (A16Q4: 0.63 ms). The Q8 design is
memory bound like the Q4 one; the PL clock and HP port are A16Q4's.

## Running

```sh
make -C soc/hls/gemv_v3/A16Q8            # C simulation, full set plus every Q8_0 x A16 file in soc/golden/vectors-a16/
make -C soc/hls/gemv_v3/A16Q8 quick      # the co-simulation set, in C
make -C soc/hls/gemv_v3/A16Q8 hls        # Vitis HLS: csim, synthesis, co-simulation, IP export
make -C soc/hls/gemv_v3/engine csim DESIGN=A16Q8 MODEL=<accel-lm-5M-Q8_0.gguf> RUN=<#104 run dir> N=<tokens>
```

## Results

On LRC [M, 2026-11-19]:
- **C simulation** (`logs/hls-A16Q8-csim-*.log`): 602 jobs bit exact, the 132 Q8_0 x A16 vector files
  included; the quick, debug, rounding-sweep and perf sets pass. A deliberate fault (the two half-blocks'
  activations swapped) fails the quick set.
- **Engine, C simulation** (`logs/engine-csim-A16Q8-*.log`): with accel-lm-5M Q8_0, every token of #104's
  three prompts, 91 (HellaSwag), 117 (ARC-Easy) and 26 (IFEval), bit exact with `soc_eng_forward` in all
  4,096 logits and every K and V record.
- **`accel_test`** against the kernel in C simulation (`logs/accel-A16Q8-*.log`): `--core A16Q8 --vectors`
  151 jobs on HellaSwag's decode vectors, the prompt vectors too; `--engine`, 5 tokens bit exact.
- **Engine co-simulation** (`engine/run_cosim.tcl`, `logs/engine-cosim-A16Q8-20261119-183027.log`): three
  tokens (HellaSwag, positions 0 to 2) bit exact through the RTL, and the 7 header corruptions give
  `ERR_MODEL`. A token is **324,942 cycles + about 247 x position, 1.30 ms at 250 MHz**.

**Bitstream** (`llama_accel_v3_A16Q8` from `2f5c47fee`, clean tree, `logs/llama_accel_v3_A16Q8_*.rpt`): the
five co-simulation sets pass in RTL (perf288 1,550 cycles and perf768 3,598 for 64 rows of 21 and 51 beats:
one beat per cycle). 250 MHz, WNS +0.026 ns, WHS +0.017 ns; 34,591 LUTs (49.0%), 26,881 registers, **143
DSPs (39.7%)**, 52.5 BRAM tiles (24.3%): 14 DSPs and about 1,200 fewer LUTs than A16Q4, the products having
moved from LUT adder trees to DSPs. The worst path is A16Q4's, in the shared engine (attention's weighted
sum, 3.761 ns against 3.750): the Q8 core is not the limit. Against v2's 239 DSPs, 96 freed.

**On the board** [M, 2026-11-19, MRD mode, `logs/board-A16Q8/`], through `accel_board_test.sh` (grader
order):
- `accel_test --core A16Q8 --repeat 3 --cached --vectors`: **1,089 jobs, 0 failed**, the 132 Q8_0 x A16
  files bit exact. Fastest of 3, single vector:

| Matrix | rows x cols | time | weight rate |
| --- | --- | ---: | ---: |
| accel-lm-5M q/k/v/o | 288 x 288 | 26.3 us | 3.51 GB/s |
| accel-lm-5M q+k+v | 864 x 288 | 76.2 us | 3.63 GB/s |
| accel-lm-5M gate/up | 768 x 288 | 68.0 us | 3.61 GB/s |
| accel-lm-5M down | 288 x 768 | 64.5 us | 3.64 GB/s |
| accel-lm-5M output | 4,096 x 288 | 352.8 us | 3.72 GB/s |
| largest v3 job | 4,096 x 768 | 882.7 us | 3.79 GB/s |

- `accel_test --core A16Q8 --cached --settle-us 20000 --repeat-token 3 --engine` with accel-lm-5M Q8_0:
  **234 tokens, every one bit exact** with `soc_eng_forward` in all 4,096 logits and every K and V record.
  Time per token (the lesser of the settled first run and its three repeats; they agree, medians 1,442.8 and
  1,443.1 us), worst residual 2.2 us:

> **1,396 us + 1.0 us x position** (mean 1,444 us over the prompts, about 690 tokens/s from the engine alone)

  About 96 us over co-simulation (A16Q4: 74 us), DDR latency co-simulation does not model.
