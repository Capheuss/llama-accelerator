# Profile of MNN-Pocket-0.3B Q8_0 on this llama.cpp revision (issue #3)

The model is MNN-Pocket-0.3B-Instruct Q8_0 (the team's choice, see `baseline.md` section 4). It is compared throughout with the
baseline model, Qwen2.5-0.5B-Instruct Q8_0 (Lab 1 and PLAN's model, row P in `baseline.md`). Everything below was measured on
the Ultra96 on 2026-11-13 with a build of this repository (commit 05bcd6783, build 12369, GCC 11.2, static aarch64, cmake
command in [../README.md](../README.md)), except the gprof runs, which used commit 3eec89e37. Raw data is in
[profile-data/](profile-data/). Model SHA-256 is `31eb5db92b2e02a80e9e3a9316aa83120cbee98e4f4a22ca19015ba601dbd690`.

## 1. Tensors and MACs per token

Architecture `qwen3`: 28 layers, hidden size 896, FFN size 2560, 14 attention heads and 2 KV heads, vocabulary 65,536.
`llama-bench` prints this file as "qwen3 1.7B Q8_0". "qwen3" is the architecture stored in the GGUF; "1.7B" is only a size class
(`src/models/qwen3.cpp:7` gives every 28-layer qwen3 model with a hidden size other than 1024 that label, and this one has 896),
so the label does not mean a different model. The parameter count (361.55 M) and size (366.5 MiB) are those of the MNN file, see
[profile-data/llama-bench-mnn-pocket-0.3b.md](profile-data/llama-bench-mnn-pocket-0.3b.md). Full tensor list:
[profile-data/tensors-mnn-pocket-0.3b.txt](profile-data/tensors-mnn-pocket-0.3b.txt).

| Group | Shape of one tensor | Tensors | Type | MACs per token | Share |
| --- | --- | ---: | --- | ---: | ---: |
| `ffn_gate` | 896 x 2560 | 28 | Q8_0 | 64,225,280 | 21.2% |
| `ffn_up` | 896 x 2560 | 28 | Q8_0 | 64,225,280 | 21.2% |
| `ffn_down` | 2560 x 896 | 28 | Q8_0 | 64,225,280 | 21.2% |
| `attn_q` | 896 x 896 | 28 | Q8_0 | 22,478,848 | 7.4% |
| `attn_output` | 896 x 896 | 28 | Q8_0 | 22,478,848 | 7.4% |
| `attn_k` | 896 x 128 | 28 | Q8_0 | 3,211,264 | 1.1% |
| `attn_v` | 896 x 128 | 28 | Q8_0 | 3,211,264 | 1.1% |
| `output.weight` | 896 x 65,536 | 1 | Q8_0 | 58,720,256 | 19.4% |
| **Total** | | **197** | | **302,776,320** | |

- Every matrix weight is Q8_0. `token_embd.weight` is also Q8_0 (896 x 65,536) but is only a table lookup (no MACs), because
  the output projection is a separate tensor.
- The only tensors that are not Q8_0 are 113 one-dimensional F32 tensors: the layer norms (`attn_norm`, `ffn_norm` of 896
  values, `attn_q_norm`, `attn_k_norm` of 64 values, per layer) and `output_norm`. There are no biases.
- Not counted: attention over the KV cache (`flash_attn_ext`, F16), which grows with context and is not a weight matmul.
- Reference check on the PLAN model: the Qwen2.5-0.5B Q8_0 GGUF (SHA-256 `ca59ca7f...`, dump in
  [profile-data/tensors-qwen2.5-0.5b.txt](profile-data/tensors-qwen2.5-0.5b.txt)) has **493,961,216** MACs per token, of which the
  output projection is 136,134,656 (27.6%) and the 24 layers 357,826,560 (72.4%). PLAN's "about 494 M" and "28%" are right.
  MNN-Pocket-0.3B needs 61% of that work per token.

## 2. Which code path a Q8_0 matmul takes (AArch64, no `asimddp`)

The board's A53 reports `fp asimd aes pmull sha1 sha2 crc32` only: no `dotprod`, no `i8mm`. Every weight matmul enters
`ggml_compute_forward_mul_mat` (`ggml/src/ggml-cpu/ggml-cpu.c:1264`) and falls through three shortcuts to the plain loop:

1. **Tiled path** (`ggml_compute_forward_mul_mat_tiled`, called at `ggml-cpu.c:1278`): returns false. `ggml_tiled_supported()`
   is hard-wired to false unless the build has AVX, AVX2 or AVX512-VNNI (`ggml/src/ggml-cpu/tiled/tiled.cpp:598-603`).
2. **`llamafile_sgemm`** (called at `ggml-cpu.c:1323` before the activation is quantised and again at `:1405` after): returns false both times. Its Q8_0 case only exists for AVX and for `__ARM_FEATURE_DOTPROD`
   (`ggml/src/ggml-cpu/llamafile/sgemm.cpp:4242-4262`), which this build does not define.
3. **Repacked weights** (`ggml_cpu_extra_compute_forward`, `ggml-cpu.c:1768`): Q8_0 is only repacked when the CPU has `i8mm`
   or `dotprod` (`ggml/src/ggml-cpu/repack.cpp:5110-5120`), so no extra applies.

What runs is: the F32 activation is quantised to Q8_0 into `params->wdata` (`quantize_row_q8_0`), a barrier, then the chunk
loop (`ggml-cpu.c:1429-1476`) calling `ggml_compute_forward_mul_mat_one_chunk` (`ggml-cpu.c:1174`), which calls
`ggml_vec_dot_q8_0_q8_0` (`ggml/src/ggml-cpu/arch/arm/quants.c:1153`) once per (weight row, activation column) with `nrc` 1.
Without `dotprod`, its inner product uses the `vmull_s8` + `vpaddlq_s16` fallback `ggml_vdotq_s32`
(`ggml/src/ggml-cpu/ggml-cpu-impl.h:310`).

Evidence from the MRD gprof run ([profile-data/gprof-flat-mnn-pocket-0.3b-mrd-300mhz.txt](profile-data/gprof-flat-mnn-pocket-0.3b-mrd-300mhz.txt)):
`ggml_compute_forward_mul_mat_tiled` 12,608 calls (= 64 graph evaluations x 197 matmuls), `llamafile_sgemm` 25,216 calls
(two attempts per matmul), `ggml_vec_dot_q8_0_q8_0` 22,820,736 calls, no repacked kernel in the profile. Qwen2.5-0.5B takes the same
path: 7,098 tiled calls (= 42 x 169), 14,196 `sgemm` calls, 30,894,848 dot-product calls
([profile-data/gprof-flat-qwen2.5-mrd-300mhz.txt](profile-data/gprof-flat-qwen2.5-mrd-300mhz.txt)).

**Switches.** `GGML_CPU_TILED_MM=0` and `GGML_CPU_TILED_MM_FORCE=1` have no effect, as the source says
([profile-data/llama-bench-mnn-pocket-0.3b.md](profile-data/llama-bench-mnn-pocket-0.3b.md)): pp64 13.98, 13.95 and 13.98 tok/s (default, off, forced) and tg16
9.17 and 9.16 tok/s for off and forced. The default run's tg16 read 6.89 tok/s, which the other two did not reproduce; it is a
one-off I did not explain and did not repeat. `GGML_CPU_REPACK` is a build option (ON in this build) and does nothing here
because of item 3.

## 3. Where the time goes

**gprof, one thread, `llama-cli`, prompt "Describe a system-on-chip in two sentences."** ([baseline.md](baseline.md) section 5)

| Mode | Sampled time | `ggml_vec_dot_q8_0_q8_0` | Attention | Everything else |
| --- | ---: | ---: | ---: | ---: |
| MRD (1 CPU, 299999 kHz) | 119.11 s | **91.9%** | 2.7% | 5.4% |
| Full-speed clock (1 CPU, 1199999 kHz) | 33.33 s | 90.1% | 2.9% | 7.0% |
| Baseline Qwen2.5-0.5B, MRD | 170.93 s | 92.3% | 1.6% | 6.1% |

**Op timers (`GGML_OP_TIMERS=1`, `llama-bench`, 1 run, no warm-up).** Prefill is pp64 (64 prompt tokens in one batch) and decode is
tg32 (32 tokens, one at a time). Full mode is 4 threads at 1199999 kHz; MRD is 1 thread, `nproc` 1, 299999 kHz. Timers include
the activation quantisation inside `MUL_MAT`.

| Op | Decode full | Decode MRD | Prefill full | Prefill MRD |
| --- | ---: | ---: | ---: | ---: |
| `MUL_MAT` | 3237.9 ms (94.1%) | 48585.1 ms (97.4%) | 4336.7 ms (94.9%) | 75347.0 ms (96.9%) |
| `FLASH_ATTN_EXT` | 68.5 ms (2.0%) | 785.2 ms (1.6%) | 165.2 ms (3.6%) | 1448.3 ms (1.9%) |
| `GLU` (SwiGLU) | 58.0 ms (1.7%) | 221.8 ms (0.4%) | 28.0 ms (0.6%) | 467.1 ms (0.6%) |
| `RMS_NORM` | 41.1 ms (1.2%) | 184.5 ms (0.4%) | 23.3 ms (0.5%) | 289.5 ms (0.4%) |
| `ROPE` | 15.7 ms (0.5%) | 70.2 ms (0.1%) | 7.6 ms (0.2%) | 109.5 ms (0.1%) |
| `ADD`, `SET_ROWS` | 17.5 ms (0.5%) | 55.6 ms (0.1%) | 9.9 ms (0.2%) | 60.2 ms (0.1%) |
| **Total** | **3439.1 ms** | **49903.8 ms** | **4571.1 ms** | **77722.9 ms** |
| Per token | 107.5 ms | 1559.5 ms | 71.4 ms | 1214.4 ms |
| `llama-bench` rate | 9.13 tok/s | 0.64 tok/s | 13.95 tok/s | 0.82 tok/s |

Reading it:

- **One op is the whole run.** `MUL_MAT` is 94 to 97% in every case, and gprof puts 90 to 92% in the single dot-product
  function under it. Outside the matmul, the other ops cost 6.3 ms per decoded token at full speed and 41 ms per token in MRD.
- **Time follows MACs.** Per tensor group, share of `MUL_MAT` time matches share of MACs within 0.5 points in decode
  (for example `output.weight` 18.9% of time against 19.4% of MACs in MRD), and the matmul rate is flat across tensors:
  about 3.0 GMAC/s at four threads, **0.199 GMAC/s in MRD** (9.69 GMAC in 48.6 s). Prefill runs the matmul at 3.62 GMAC/s
  (full) and 0.208 GMAC/s (MRD).
- **MAC check.** The 197 `MUL_MAT` tensor names in the timer output are exactly the 197 matrix weights in the dump (none
  missing, none extra). In the decode runs each is called 32 times (once per token), so the MACs implied by the timers are
  32 x 302,776,320 = 9,688,842,240, equal to the dump (0.000% difference). This confirms that the tensor table covers every
  matmul; it is not an independent measurement of the arithmetic.

## 4. Prefill versus decode

- Prefill costs 71.4 ms per token against 107.5 ms for decode at full speed (1.5x), and 1214 ms against 1560 ms in MRD (1.3x).
  Decode also runs the 58.7 M-MAC output projection for every token (19% of decode matmul time), while prefill needs logits for
  the last prompt token only (0.4% of prefill matmul time).
- **The benchmark is mostly prefill.** In a full-mode run of the 50 ranking items
  ([profile-data/item-prompts.csv](profile-data/item-prompts.csv)), 40 items generate a single token (HellaSwag and ARC-Easy,
  scored from log-probabilities) and 10 (IFEval) generate 13 to 242 tokens. Prompts are 20 to 139 tokens (median 74, 3701 in
  total): HellaSwag 73 to 139, ARC-Easy 35 to 108, IFEval 20 to 39.
- **Against the 60 s item limit in MRD mode.** Using the MRD rates measured above (0.82 tok/s prefill, 0.64 tok/s decode, assumed
  linear in prompt length), a prompt of more than 49 tokens needs over 60 s of prefill alone. That is 38 of the 50 items;
  including generation, 47 of 50 exceed 60 s, and the longest item would take about 420 s. At full speed none of them does (the MNN model's
  slowest item in the 300 s run took 31.8 s). So the default 60 s `--item-timeout` would score most items 0 in a CPU-only MRD run,
  and prefill speed, not only decode speed, decides whether items time out. This is a projection from rates, not an MRD run of
  the whole benchmark; an earlier MRD run with one item per section took 96 s, 92 s and 116 s per item.

## 5. Comparison with the baseline model (Qwen2.5-0.5B Q8_0)

The baseline model was measured the same way on 2026-11-13: op timers with `llama-bench` (full 4 threads, MRD 1 thread,
`nproc` 1, 299999 kHz), gprof in MRD mode with the same prompt, and the benchmark in full mode (row P in `baseline.md`). Raw data:
`profile-data/*qwen2.5*`. Qwen's timer tensor names also equal its dump (169 matrices, each called once in prefill and 32 times
in decode; implied MACs 15,806,758,912 = 32 x 493,961,216, 0.000% difference).

| | Qwen2.5-0.5B (baseline) | MNN-Pocket-0.3B | MNN / baseline |
| --- | ---: | ---: | ---: |
| Layers, hidden, FFN, vocabulary | 24, 896, 4864, 151,936 | 28, 896, 2560, 65,536 | |
| Weights in the model (`llama-bench`) | 638.74 MiB | 366.51 MiB | 0.57 |
| Matrix products per token | 169 | 197 | 1.17 |
| MACs per token | 493,961,216 | 302,776,320 | **0.61** |
| Output projection share of MACs | 27.6% | 19.4% | |
| Non-Q8_0 tensors | 121 F32 (norms, biases) | 113 F32 (norms) | |
| Benchmark score, full mode (`baseline.md` section 1) | 51.9 | 43.2 | -8.7 points |
| Benchmark decode, prefill (tok/s), `llama-server` | 5.59, 9.53 | 9.18, 13.83 | 1.64, 1.45 |
| Benchmark median TTFT, wall time | 3.17 s, 522 s | 2.40 s, 347 s | |
| `llama-bench` decode tg32, full 4 threads | 5.62 tok/s | 9.13 tok/s | **1.62** |
| `llama-bench` decode tg32, MRD | 0.40 tok/s | 0.64 tok/s | **1.6** |
| `llama-bench` prefill pp64, full / MRD | 9.84 / 0.58 tok/s | 13.95 / 0.82 tok/s | 1.42 / 1.41 |
| Meets 0.5 tok/s decode in MRD? | **No** (0.40) | **Yes** (0.64) | |
| gprof share in the Q8_0 dot product (MRD) | 92.3% | 91.9% | |
| `MUL_MAT` share of decode time, full / MRD | 96.0% / 98.4% | 94.1% / 97.4% | |
| Matmul rate in decode, full / MRD | 2.93 / 0.201 GMAC/s | 2.99 / 0.199 GMAC/s | |
| Decode time per token, full / MRD | 175.7 / 2493 ms | 107.5 / 1560 ms | |
| Prefill time per token, full / MRD | 101.4 / 1730 ms | 71.4 / 1214 ms | |
| Non-matmul ops per decoded token, full / MRD | 7.1 / 40.2 ms | 6.3 / 41.2 ms | |
| `output.weight` share of decode matmul time, full / MRD | 27.1% / 27.3% | 19.3% / 18.9% | |

What the comparison shows:

- **Speed follows MACs.** MNN-Pocket-0.3B does 0.61 of the baseline's MACs per token and decodes 1.6 times faster at both clocks: both models run the
  matmul at the same rate (3.0 GMAC/s at four threads, 0.20 GMAC/s in MRD), so decode time is the MAC count divided by that rate plus
  about 40 ms of other work in MRD. The profile and the hook are the same for both models.
- **MNN-Pocket-0.3B passes the MRD decode target and the baseline does not,** on the CPU alone (0.64 and 0.40 tok/s against 0.5). This agrees with the
  issue's estimate of 0.3 to 0.45 tok/s for the baseline and with section 2 of `baseline.md` (0.7 for MNN-Pocket-0.3B with the plain `llama-cli` build).
- **MNN-Pocket-0.3B gives up 8.7 benchmark points** (43.2 against 51.9; the 50-item suite is noisy, but repeated runs reproduced scores exactly).
- **Prefill is the weak point of both.** At the MRD prefill rate (0.58 tok/s for the baseline, 0.82 for MNN-Pocket-0.3B) a prompt of 50 tokens or more
  already costs more than 60 s for MNN-Pocket-0.3B, and more than 85 s for the baseline; the benchmark's prompts are 20 to 139 tokens (section 4,
  measured on MNN-Pocket-0.3B; the baseline's token counts were not measured).

## 6. Figures in PLAN

| Figure | PLAN said | Measured |
| --- | --- | --- |
| MACs per token, Qwen2.5-0.5B Q8_0 | about 494 M, output 28% | 493,961,216, output 27.6%. Confirmed from the GGUF dump. |
| MACs per token, MNN-Pocket-0.3B Q8_0 | not stated | 302,776,320, output projection 19.4% |
| Share of time in the Q8_0 dot product (one thread, MRD) | about 89% (Lab 1, Qwen2.5-0.5B, older llama.cpp) | **92.3%** for Qwen2.5-0.5B on this revision (gprof, MRD); 91.9% for MNN-Pocket-0.3B. Corrected from 89%. |
| Matrix-vector products per token | about 170 | 169 for Qwen2.5-0.5B (24 x 7 + 1), 197 for MNN-Pocket-0.3B (28 x 7 + 1) |
| Non-matmul CPU work per token in MRD (`T_cpu_rest`) | about 0.28 s [E] | about 40 ms measured, for both models (activation quantisation, about 0.3% of time, sits inside `MUL_MAT`). The estimate was about 7 times too high. |

`project-documents/PLAN.md` section 4.2 now records these. Consequence for the accelerator rate: with `T_cpu_rest` of 40 ms, 0.5 tok/s needs
a matmul rate of about 0.25 GMAC/s for the baseline (494 M MACs) and about 0.15 GMAC/s for MNN-Pocket-0.3B (303 M MACs); the CPU alone gives 0.20.

## 7. Hook point for the HAL

Every Q8_0 matrix reaches `ggml_compute_forward_mul_mat` (`ggml/src/ggml-cpu/ggml-cpu.c:1264`): the timer output lists 197
(MNN-Pocket-0.3B) and 169 (baseline) distinct `MUL_MAT` tensors, all of them weights, and attention uses `flash_attn_ext`, not `MUL_MAT`.

**Recommended hook:** inside that function, for `src0->type == GGML_TYPE_Q8_0`, **right after the barrier that follows the
activation quantisation (`ggml-cpu.c:1396`) and before the second `llamafile_sgemm` try (`:1405`) and the chunk loop
(`:1429-1476`)**. At that point `src0` is the Q8_0 weight matrix, `params->wdata` holds the activations already quantised
to Q8_0, all threads are synchronised, and the three shortcuts in section 2 have already declined, so replacing the chunk loop
changes nothing else. One job is then one weight matrix against one activation column (decode) or `ne11` columns (prefill).
Open points for the HAL: the hook runs on every thread (`params->ith`, `params->nth`), so one thread should issue the job and
the others wait at a barrier; and the weights must be in memory the accelerator can read (see the pinned-memory helper), which
is a separate question from this hook.

**Alternatives:** the same function's entry (before `ggml-cpu.c:1278`), if the accelerator should also take the activation
quantisation (0.3% of time); or an extra buffer type, the mechanism repacking uses (`ggml_cpu_extra_compute_forward`,
`ggml-cpu.c:1768`), which would also place the weights in accelerator-visible memory but needs a buffer type implemented.
Hooking `ggml_vec_dot_q8_0_q8_0` itself is not recommended: it is called 22.8 million times per run, so per-call overhead would
dominate.

## 8. Limits of these measurements

- One run of each timer and `llama-bench` measurement (`-r 1`); only the benchmark-wide figures have repeat runs elsewhere.
- Timer runs use `llama-bench`, not `llama-server`; the item prompt lengths come from a `llama-server` benchmark run (b12285) on MNN-Pocket-0.3B only.
- gprof limits (inlining distorts the call graph, libc time is not sampled) are in `baseline.md` section 5.
- The Lab 1 profile file `~/prof_llama/llama.perf` the issue mentions was not on the board (the folder held only a `llama-cli`
  binary dated Sep 13, kept as `llama-cli.lab-prev`), so there was no Lab 1 profile to compare with beyond PLAN's 89%.
- The 6.89 tok/s tg16 reading in section 2 is unexplained.
