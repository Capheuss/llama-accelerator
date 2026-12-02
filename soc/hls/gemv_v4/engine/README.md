# soc/hls/gemv_v4/engine/

The whole-model engine (#81 Part B): accel-lm-5M or tiny-lm-8M, one token per job, in the PL. **One
engine for every v3 design.** It never sees the weight format: RMSNorm, RoPE, attention over the KV
cache, softmax, SwiGLU, the residual adds and the sequencer work on activations only. Each design
directory (`../A16Q4/`, later `../A16Q8/` or `../A8Q8/`) supplies its GEMV core and builds its own
bitstream; A8Q8 adds one A16 -> A8 step in front of its core. The sequencer knows the weight record size
for addresses, nothing else.

**v4 (#125), A16Q4 only:** the same results, bit for bit, in less time. A weight reader on its own AXI read
master (`m_axi_gmemw`, HP1) streams every GEMV's weights of the job into a FIFO ahead of the GEMVs (`SOC_GEMV_WQ_DEPTH`, 1,024 beats since
#128; 4,096 in #125's builds);
the GEMV results go straight into the next step's per-element work (`engine_sink`: the q/k/v copies, the
residual adds with RMSNorm's sum of squares, SwiGLU, V's block maxima); every other conversion takes its block
maxima in the loop that makes the values and rounds its values eight a cycle. `HLS_CFLAGS=-DSOC_GEMV_KV8=1`
builds the A8 KV cache (`HW_CAPS.KV8`, INTERFACE.md 11.7). The core interface (`engine_core.h`) changed with
it: only A16Q4 (`../A16Q4/`) implements it; v3's engine and cores stay in `soc/hls/gemv_v3/`.

## v4 results (#125, 2026-12-01)

gen-L2nm-ow8 (Tractorman/accel-gen-9M-GGUF, 2 layers, Q4_0), the iteration 8 model. v3 for comparison is
iteration 8's bitstream with PR #124's host side.

| | v3 | v4 A16 | v4 A8 KV (`-DSOC_GEMV_KV8=1`) |
| --- | --- | --- | --- |
| C simulation, 512 positions [M] | | bit exact | bit exact |
| Co-simulation, positions 0 to 2 [M] | 194,526 cycles + 240 x position (accel-lm-5M) | bit exact, 132,460 cycles max | bit exact, 132,076 cycles max |
| Board, `accel_test --engine`, positions 0 to 511 [M] | | 512 tokens bit exact in every logit and KV record, repeats identical | the same, against the golden A8 model |
| Engine time per token, fit against position [M] | 650.3 + 0.666 x pos us | **564.7 + 0.729 x pos us** | **563.3 + 0.397 x pos us** |
| `benchmark.py`, MRD, mean of 3 [M] | 1,220.73 tok/s | **1,331.0 tok/s** (+9.0%) | **1,377.9 tok/s** (+12.9%) |
| Score / generated tokens [M] | 31.7 / 730 | 31.7 / 730 | 32.9 / 757 |
| LUTs / registers / DSPs / BRAM tiles [M] | 35,889 / - / 129 / 47 | 54,527 / 37,114 / 128 / 57.5 | 55,891 / 42,000 / 192 / 57.5 |
| Timing at 250 MHz [M] | met | WNS +0.025 ns after re-placement (below) | WNS +0.003 ns, `build.tcl` as is |

Board runs: MRD mode, `soc/tests/v4_board.sh` (the engine sweep, then the HAL in grader order and
`benchmark.py` through `cpu_profile_board.sh`), then three alternating benchmark-only runs of each bitstream
(A16 1,333.89, 1,331.47, 1,327.66; A8 KV 1,376.94, 1,383.94, 1,372.67). The fits' median residuals are 0.6 to
1.5 us. Against v3, the fixed part of a token is about 86 us shorter: the weight stream runs ahead of the GEMVs,
and the element loops between them are gone or overlapped. The cost per position is about 0.06 us higher than
v3's, possibly the weight reader prefetching during attention and competing with the KV reads for DDR (not
measured).

**A8 KV cache:** attention reads 19 beats a record instead of 37 and runs 16 lanes a beat, so it costs 0.40
instead of 0.73 us a position: +46.9 tok/s (+3.5%) over v4 A16 at the benchmark's positions (mean 82), more
with longer contexts (18% of the engine time at position 511). The narrower KV cache changes the model's
outputs (score 32.9, 757 tokens generated against 31.7 and 730); the hardware matches the golden model at
`soc_eng_kv_bits = 8` bit for bit. Fitting it took two changes, both only in the KV8 build: the weighted sum
shifts p once a beat for its 16 lanes and multiplies by each int8 value in a DSP (`(p 2^sh) v = (p v) 2^sh`,
one shifter instead of 16, about 8.7k LUTs in the HLS estimate), and q converts at 8 values a cycle instead of
16 (about 4.4k LUTs, 18 cycles a layer). Before them the design needed 72,167 LUTs of the ZU3EG's 70,560.

**A16 timing:** `build.tcl`'s implementation misses by 76 ps (WNS -0.076 ns) on the attention weighted sum's
accumulator path. Re-placed from its `soc_bd_wrapper_opt.dcp` with `place_design -directive
ExtraPostPlacementOpt`, `phys_opt_design -directive AggressiveExplore` and `route_design -directive
AggressiveExplore`, it meets (WNS +0.025 ns, WHS +0.009 ns). That bitstream is the one measured above; it is
not in `soc/overlay/`, which takes only `build.tcl`'s own output.

**Weight FIFO depth (#128, 2026-12-01):** the first builds' 4,096-beat FIFO (512 Kbit) is a quarter of the ASIC
estimate and takes the design over the MRD's 0.5 mm², so the default is 1,024 beats. `build.tcl` from `c58f7a25b`
(clean tree, `-DSOC_GEMV_KV8=1 -DSOC_GEMV_WQ_DEPTH=N`), each on the board in MRD mode with gen-L2nm-ow8 through
`v4_board.sh` (512 positions bit exact, validate 0 bad tokens, score 32.9), then three alternating benchmark-only rounds:

| FIFO (beats) | Area, 28 nm (ideal) [M+E] | Engine time per token [M] | At position 82 | `benchmark.py`, mean of 3 [M] | LUTs / BRAM tiles | WNS |
| ---: | ---: | --- | ---: | ---: | --- | ---: |
| 4,096 (#125) | 0.589 mm² | 562.8 + 0.397 x pos us | 595.3 us | 1,380.3 (1,374.42, 1,384.16, 1,382.33) | 55,891 / 57.5 | +0.003 ns |
| 2,048 | 0.516 mm² | 566.8 + 0.397 x pos us | 599.4 us | 1,363.3 (1,377.69, 1,359.34, 1,352.96) | 55,589 / 50.5 | +0.154 ns |
| **1,024** (submitted) | **0.480 mm²** | **571.6 + 0.393 x pos us** | 603.8 us | **1,366.8** (1,373.56, 1,357.68, 1,369.18) | 56,004 / 47 | +0.083 ns |

Fits: the smallest of each job's three runs (the 4,096 row is #125's run at 12:04, fitted the same way). 1,024 costs
8.5 us a token, as `soc/model/overlap_model.py` predicted (8.7), about 1% of `benchmark.py`; 2,048 is 4.1 us faster
than 1,024 in the engine, below the benchmark's run-to-run spread (about ±10 tok/s), and does not fit. The ASIC runs
are `soc/asic/run_asic.sh v4_A16Q4_kv8_wq<N>`; the submitted design's is `soc/asic/summary_v4_A16Q4_kv8_wq1024.md`.

**An RTL-only bug, found on the board and in co-simulation:** `engine_sink`'s mode parameter was named `sink`,
the same as the core's dataflow process `sink()`. HLS renamed the port `sink_x` (the log's `RTGEN 206-101`
warning) and tied it to 0 in the RTL (`.sink_x(3'd0)` in `soc_gemv_sink.v`), so every GEMV ran as a T32 sink:
V's block exponents, the residual adds, the gate and SwiGLU never happened. C simulation stayed bit exact;
co-simulation and the board were wrong from layer 0's V record on (K exact, V's exponents all 0). The
parameter is `mode` and the process `sink_out` now. Lesson: no parameter may share a name with a function
in the same design, and check a design's `RTGEN 206-101` renames. With the bug, HLS had removed the other
sink modes' logic, so that build's utilization and engine times were wrong too. `tb_engine` prints each
record's first differing bytes with `TB_DIFF=1`.

```sh
S=$PWD/soc/work   # co-simulation, from the repository root (about 10 minutes for 3 tokens)
ENG_MODEL=$S/models/gen-L2nm-ow8-QAT-Q4_0.gguf ENG_RUN=<#104 run dir> ENG_N=3 [HLS_CFLAGS=-DSOC_GEMV_KV8=1] \
    vitis_hls -f soc/hls/gemv_v4/engine/run_cosim.tcl
```

**Fixed point throughout** (decided 2026-11-19): no floating-point hardware anywhere, every format
bit-defined by the golden model, `soc/golden/engine.{h,c}`, which the HLS engine must match bit for bit.
Accuracy is checked against #104's whole-model reference tensors (ggml, F32), stage by stage, then by
`benchmark.py`.

## The model (GGUF header [M])

Llama, 3 layers, width 288, FFN 768, 6 heads of 48 (no grouped KV), context 512, vocabulary 4,096.
RMSNorm epsilon 1e-5 (the float 9.999999747e-06), F32 norm weights. RoPE base 10,000 over all 48
dimensions, llama "normal" mode (adjacent pairs). `token_embd` is its own Q4_0 (or Q8_0) table, not tied
to `output`. tiny-lm-8M has the same widths with 6 layers.

## Ranges ([M], #104's reference tensors, both models, 3 prompts, prompt and decode)

| Tensor | max abs | Note |
| --- | ---: | --- |
| residual (`ffn_inp`, `l_out`) | 1,438 | a few channels are large at every token (p99.9 1,258) |
| `ffn_out` (down projection) | 1,281 | the source of those channels |
| `ffn_swiglu` | 303 | heavy tail: p99.9 76 |
| `attn_out` (o projection) | 73 | |
| Q, K after RoPE | 19 | |
| V, attention output | 8.8 | |
| norm outputs | 4.1 (final 29) | the GEMV inputs, as A16 |
| softmax | 1 | down to 1e-13 |
| logits | 34 | |
| norm weights | 0.04 .. 4.92 | all positive |

## Formats (decided so far)

| Quantity | Format | Why |
| --- | --- | --- |
| Residual stream, engine vectors | **X32**: int32, 19 fraction bits (+-4,096) | 1,438 with headroom; 2^-19 resolution |
| GEMV result | the core's exact sum (units 2^-56) rounded once to X32, nearest even | the engine's counterpart of the standalone job's FP32 rounding |
| Norm weights | 24 bits unsigned, 21 fraction bits | 0.04 .. 4.92; at most 1.2e-5 relative error |
| 1/rms | 34 bits, 24 fraction: `r = round(sqrt(floor(n 2^86 / (sum x^2 + n eps))))` | one integer division and one integer square root, exact; relative error ~1e-7 |
| Norm output | `x_i r w_i` exact (units 2^-64), then A16 | straight into the GEMV, one rounding |
| RoPE | table of 512 positions x 24 frequencies, cos and sin as int18 (16 fraction bits), from double `cos`/`sin`; each rotate rounded once to X32 | 12 BRAM36; 1.5e-5 per entry |
| KV cache | one A16 record per position for K (after RoPE) and one for V: 592 bytes each, in DDR | the GEMV input format, so the same conversion; half X32's bytes, about ggml's FP16 (576) |
| Scores | q as A16; the exact dot product over the head (units 2^-64; a term < 2^88 for values from X32), x round(2^32/sqrt(48)), rounded once to X32 | |
| Softmax | running maximum m; z = (m - s) x round(log2(e) 2^30), rounded to 2^-12; p = round(T[z mod 4096] x 2^-(z div 4096)), T[f] = round(2^24 x 2^(-f/4096)); p is 2^24 at the maximum | one 4,096 x 24-bit table (1 BRAM36); 2^-13 per step |
| Weighted sum | acc_d = sum p v exactly (units 2^-56, < 2^88); R = floor((2^56 + S/2) / S) once per head; out = round(acc R 2^-69) to X32 | one division per head, not per element |

| Sigmoid | 8,193 entries round(2^24 sigma(-16 + i 2^-8)), 24 bits, linear interpolation (one multiply, rounded once); 0 below -16, the last entry from 16 | 6 BRAM36; worst 2.3e-7 (bound 2.5e-7). Chosen over the exp2 table plus a division (worst 2.1e-5, and a divider per element) |
| SwiGLU | g x sigma(g) x u exactly (units 2^-62), then A16, one rounding | the down projection's input |

| Embedding | the token's row of `token_embd`, read as a weight record of the model's format (one 176-byte Q4_0 or 320-byte Q8_0 row); element q x FP16 scale to X32, one rounding (exact unless the scale is below 2^-19) | the layer-0 input; replaces llama.cpp's CPU `get_rows` |
| o projection input | the X32 attention output as A16 | |
| Logits | the output projection's 4,096 results as X32 (+-4,096; observed 34); the HAL converts them for llama.cpp | |

The golden model is complete: `soc_eng_forward` runs one token at one position through every layer
(embedding, then per layer RMSNorm, q/k/v, RoPE, the KV cache write, attention, o, residual, RMSNorm,
gate/up, SwiGLU, down, residual), then the final norm and the logits. The model is `soc_eng_model`
(every matrix as weight records, norm weights in fixed point), the tables `soc_eng_tables`, the KV cache
`soc_eng_kv` (per layer 512 records for K and for V).

## Results ([M], `make -C soc/golden check-engine`, 2026-11-19, `logs/golden-engine-*.log`)

Each stage is fed the reference's own input and compared with the reference's output. Relative RMS and
the worst error per element (in units of its 32-element block's maximum); next to them, ggml's own Q8_0
quantization of the same reference, which is what the CPU path's activations lose:

| Stage (both models) | rel RMS | worst / block max | Q8_0 for comparison |
| --- | ---: | ---: | ---: |
| RMSNorm, layers (274,752 values) | 3.5e-5 | 3.2e-5 | 5.9e-3 / 3.9e-3 |
| RMSNorm, output (1,728) | 3.9e-5 to 4.3e-5 | 3.0e-5 | 6.9e-3 / 3.9e-3 |
| RoPE, Q and K (204,768 each) | 6.3e-6 | 1.5e-5 | 5.9e-3 / 3.9e-3 |

The norm error is the A16 rounding itself (half a step is up to 2^-15 of the block maximum); the
criterion is one step.

**Attention** is checked against double precision from the same F32 inputs (the reference's Q and K
after RoPE, and V, for every position), because ggml's own attention is not exact (FP16 K cache, q
rounded to FP16): its numbers are shown against the same double reference. The KV cache is built from
the reference's K and V; each token attends to positions 0 through its own; decode uses the prompt's
cache plus the token's own entry. The criterion: at least as accurate as ggml, and rel RMS below 1e-4.

| Attention (both models, every layer, token and prompt) | ours vs double | ggml vs double |
| --- | ---: | ---: |
| softmax (210,186 probabilities), rel RMS / worst of the row max | 6.1e-5 / 4.5e-4 | 3.2e-4 / 2.4e-3 |
| output, sum p v (204,768), rel RMS / worst of the head max | 6.6e-5 / 4.0e-4 | 3.6e-4 / 2.7e-3 |

Ours is about 5x closer to exact than ggml; most of what remains is the exp2 table's step (2^-13).

**SwiGLU** against double silu(g) u from the reference's own F32 gate and up (368,640 values per model):
rel RMS 6.5e-5, worst 3.1e-5 of the block maximum, which is the A16 rounding alone (criterion: one A16
step, as for RMSNorm). ggml computes this op in F32 (5e-8), but then quantizes it to Q8_0 for the down
projection: 1.0e-2 rel RMS, the column to compare with. The sigmoid by exp2 table plus a division gave
the same rel RMS but a worst of 9.0e-5, its own sigmoid error showing through.

**The full forward pass** ([M], both models): each prompt's real tokens (91, 117 and 26 of them), then the
generated token, through `soc_eng_forward` with its own GEMVs and KV cache, against a double-precision
forward pass of the same weights (the exact answer); ggml's reference tensors (the CPU path) against the
same:

| Full pass vs double | ours rel RMS / worst | ggml rel RMS / worst |
| --- | ---: | ---: |
| residual after every layer, Q8_0 model (138,240 values) | 8.1e-5 / 4.6e-4 | 1.2e-2 / 5.2e-2 |
| logits, Q8_0 model (6 x 4,096) | 1.5e-4 / 3.5e-3 | 2.9e-2 / 2.5e-1 |
| residual, QAT Q4_0 model | 7.4e-5 / 3.8e-4 | 1.1e-2 / 5.4e-2 |
| logits, QAT Q4_0 model | 1.7e-4 / 9.8e-4 | 2.8e-2 / 9.8e-2 |

The engine is about 170x closer to the exact model than llama.cpp's CPU path, which loses most of its
accuracy in the Q8_0 activations. The top token agrees in all 12 cases (both models, 3 prompts, after
the prompt and after the decode step) among ours, ggml's and the double pass, and after each prompt it is
the token the model generated (355, 305, 1,231). The criterion: closer to exact than ggml, rel RMS below
1e-3, and the generated token on top. `make -C soc/golden check-engine`: 39 checks in 8.7 s.

Broken golden models fail: attention that leaves out the token's own position (full-pass logits 0.19),
RoPE on NEOX-style pairs (rel RMS 0.91), RMSNorm without its weights (1.77),
scores without 1/sqrt(48) (softmax 1.08), softmax with e^x read as 2^x (0.26), sigmoid of -g (SwiGLU 1.6).

## The HLS engine

| File | What |
| --- | --- |
| `engine_core.h` | the four hooks a design supplies (load an A16 vector, one GEMV with X32 results into an array or to DDR, decode an embedding row, its record size) and `soc_engine_token` |
| `engine.cpp` | the token job: header checks, embedding, per layer RMSNorm (bit-serial division and square root), q/k/v, RoPE, the KV writes, attention, o, residual, RMSNorm, gate/up, SwiGLU, down, residual; final norm and logits. Mirrors `soc_eng_forward` step for step |
| `gen_tables.c` | writes the RoPE, exp2 and sigmoid ROMs (`engine_tables.h`) from the golden model's own table functions, at build time |
| `tb_engine.cpp`, `Makefile` | C simulation: a model image built from the GGUF (`soc/golden/model_gguf.h`, `soc_eng_build_image`), real prompt tokens through `soc_engine_token` and `soc_eng_forward`, every token's logits and K and V records bit exact; header corruptions give `ERR_MODEL` |

The design's top level (`../A16Q4/soc_gemv.cpp`) runs the token job when `FLAGS` has `SOC_V3_FLAG_TOKEN`
(after `soc_v3_check_token`), and reports `HW_CAPS.ENGINE`. Its GEMVs are the core's one `run_rows`
instance, shared with the standalone job.

```sh
make -C soc/hls/gemv_v4/engine MODEL=<dir>/accel-lm-5M-QAT-Q4_0.gguf RUN=<#104's vectors>/accel-lm-5M-QAT-Q4_0/hellaswag N=91
```

**C simulation** [M, 2026-11-19, `logs/engine-csim-*.log`]: with A16Q4, every token of #104's three
prompts, 91 (HellaSwag), 117 (ARC-Easy) and 26 (IFEval), bit exact with `soc_eng_forward` in all 4,096
logits and every K and V record, attention out to 117 positions; 7 header corruptions each give
`ERR_MODEL` and write nothing. A16Q4's own testbench adds the token job's register checks (10 cases).

**Co-simulation** [M, `engine/run_cosim.tcl`, `logs/engine-cosim-20261119-112925.log`]: two whole tokens
(HellaSwag, positions 0 and 1) through the RTL of A16Q4's top level with `FLAGS = SOC_V3_FLAG_TOKEN`, bit
exact with `soc_eng_forward` in every logit and K and V record, and the 7 header corruptions give
`ERR_MODEL` in RTL. A token is about 405,000 cycles (the longest transaction 412,172), **about 1.65 ms at 250
MHz, about 600 tokens/s from the engine alone**. The GEMVs stream about 157,000 beats a token; most of the
rest is element loops that run at 2 cycles per element or are not pipelined yet (residual adds, copies,
A16 conversions, RoPE, the RMSNorm sums, attention's loops): the next optimization.

**On the board** [M, 2026-11-19, MRD mode, PL clock 249.998 MHz, `soc/overlay/llama_accel_v3_A16Q4.bit` from
`eaae16620`, `logs/board-A16Q4-engine/`]: `accel_test --core A16Q4 --engine` with accel-lm-5M-QAT-Q4_0 on
every token of #104's three prompts, **234 tokens, every one bit exact** with `soc_eng_forward` in all
4,096 logits and every K and V record. The standalone GEMV job in the same bitstream: 1,089 jobs bit exact.
Time per token, from `AP_START` to finished, is linear in the position (ARC-Easy, 117 tokens, worst
residual 35 us):

> **1.68 ms + 59 us x position**

The fixed part matches co-simulation (1.65 ms). The 59 us is attention: about 19.4 us, 4,850 cycles, per
cached position per layer, because the K and V records are read beat by beat and the dot products and
weighted sums run one element at a time. At the benchmark's positions (prompts up to 223 tokens, plus up
to 256 generated) that is 8.5 ms at position 116 and 29.7 ms at 479 (34 tokens/s): attention is the next
fix (burst reads of the records, parallel heads, a wider weighted sum), toward about 150 to 300 cycles per
position per layer.

**Out-of-context place and route at 250 MHz** (engine and A16Q4 core) [M]: 23,389 LUTs (33.1%), 22,924
registers, 104 DSPs (28.9%), 61 BRAM tiles (28.2%); WNS +0.174 ns, WHS +0.030 ns. One GEMV datapath
(`run_rows`) for the standalone job and every engine GEMV, one RoPE ROM.

### After pipelining (`f8491a311`)

Attention reads each K and V record as one burst and runs its scores and weighted sum at one beat per
cycle (`a3b12d251`, `434d8a8bd`; the weighted sum's 80-bit accumulator closes 250 MHz, `0d6ca7cd6`), and
every element loop (A16 conversions, RMSNorm, SwiGLU, RoPE, the copies and residual adds) runs at one
element per cycle.

**Co-simulation** [M, `logs/engine-cosim-pipe-20261119-151351.log`]: nine tokens (positions 0 to 8) bit
exact through the RTL; a token is **194,526 cycles + 240 cycles x position, 778 us at 250 MHz** and not
data dependent. The GEMVs' weight stream is about 157,000 beats (0.63 ms at one beat per cycle).

**On the board** [M, 2026-11-19, MRD mode, `soc/overlay/llama_accel_v3_A16Q4.bit` from `f8491a311`,
`logs/board-A16Q4-pipe/`]: 234 tokens of #104's three prompts bit exact in every logit and K and V
record; 1,089 standalone GEMV jobs bit exact. Measured with `--repeat-token 3` (each token's job run
again back to back) or `--settle-us 20000`, every token on ARC-Easy's first 40 positions takes

> **852 us + about 1.0 us x position** (851.3 to 897.4 us; mean 872.7 us, 1,146 tokens/s)

The 74 us over co-simulation is DDR latency co-simulation does not model. At position 479 that is about
1.33 ms. A plain run without either option reads 1.36 to 2.2 ms for most tokens: the time is wall clock
from `AP_START` to finished on the one CPU MRD leaves online, and the previous token's output (through
`tee` and `ssh`) runs on it while `accel_test` polls. The HAL (#31) should not do I/O or yield while a
token job runs.

**Place and route in the design at 250 MHz** [M, `logs/llama_accel_v3_A16Q4_utilization.rpt`]: 35,765 LUTs
(50.7%), 27,801 registers, 129 DSPs (35.8%), 52.5 BRAM tiles (24.3%); WNS +0.003 ns, WHS +0.010 ns.

### With the A16Q8 core (`2f5c47fee`)

The same engine, unchanged, with `../A16Q8/`'s core: co-simulation 324,942 cycles + about 247 x position
(1.30 ms); on the board [M, 2026-11-19, `logs/board-A16Q8/`] 234 tokens of accel-lm-5M Q8_0 bit exact,
**1,396 us + 1.0 us x position**, about 690 tokens/s from the engine alone. The Q8_0 weights are about 1.9x
Q4_0's bytes (21 beats per 288-column row against 11), and the time follows them. Details in
`../A16Q8/README.md`.
