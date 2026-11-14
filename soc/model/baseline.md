# CPU-only baseline (issue #1)

## Run metadata

| Field | Value |
| --- | --- |
| llama.cpp commit hash | Sections 1 and 3: `llama-server` b12285-e539c6d08. Section 2: `llama-cli` b10797-d80e77157. Section 5 profile: 3eec89e37 (b12304) |
| cmake command | Profile build: see section 5. The board binaries for sections 1 to 3 were prebuilt and their cmake command is not recorded |
| Board / date / who ran it | Ultra96, 2026-11-12 to 2026-11-13, vinle0 |

## Models

Rows are grouped by model (LFM2.5, MNN-Pocket, SmolLM2, Gemma 3, Qwen3), then by quantisation from smallest to largest. The run with item errors (L) is the last row of every table. IDs are unchanged so they still match the notes and the result files.

| ID | Model | Quant | File | SHA-256 |
| --- | --- | --- | --- | --- |
| B | LFM2.5-350M (LiquidAI) | Q4_K_M | LFM2.5-350M-Q4_K_M.gguf | 7e6f72643caafc9a68256686638c4d7916f2cec76d1df478d4c3ddcd95a6aed4 |
| H | LFM2.5-350M (LiquidAI) | Q5_K_M | LFM2.5-350M-Q5_K_M.gguf | e8985a31d95fab69e894216ce1712b57a55f1561093ec7cf408b781834eb8435 |
| I | LFM2.5-350M (LiquidAI) | Q6_K | LFM2.5-350M-Q6_K.gguf | 3ed48149a87dd9a0b04688780828854fc0c607d8c241af2b1100045e0d6b45c7 |
| J | LFM2.5-350M (LiquidAI) | Q8_0 | LFM2.5-350M-Q8_0.gguf | be036a757295e550098b85e13f6af2735d0fa73b41e1156a40c7d8e8e32a5766 |
| K | LFM2.5-350M (LiquidAI) | F16 | LFM2.5-350M-F16.gguf | 18e2f6b61045bed8c3e8575c01fa7898b2df5ae884964322dcf49e5d12f6eb79 |
| C | MNN-Pocket-0.3B-Instruct (taobao-mnn) | Q4_1 | MNN-Pocket-0.3B-Instruct-Q4_1.gguf | a281c127e388b16537fd3f5d31ab32d3f87739e6dc514ac1093c80d9eac8d097 |
| M | MNN-Pocket-0.3B-Instruct (taobao-mnn) | Q8_0 | MNN-Pocket-0.3B-Instruct-Q8_0.gguf | 31eb5db92b2e02a80e9e3a9316aa83120cbee98e4f4a22ca19015ba601dbd690 |
| N | MNN-Pocket-0.3B-Instruct (taobao-mnn) | F16 | MNN-Pocket-0.3B-Instruct-F16.gguf | 7c08939950b370dac6bc5e83725d6039b5af285656440b968818305c674abd0a |
| D | SmolLM2-135M-Instruct | Q8_0 | SmolLM2-135M-Instruct-Q8_0.gguf | not recorded |
| E | SmolLM2-135M-Instruct (second run) | Q8_0 | SmolLM2-135M-Instruct-Q8_0.gguf | not recorded |
| F | Gemma 3 270M IT | Q8_0 | gemma-3-270m-it-Q8_0.gguf | not recorded |
| G | Qwen3-0.6B | Q4_0 | Qwen3-0.6B-Q4_0.gguf | not recorded |
| P | Qwen2.5-0.5B-Instruct (Lab 1 reference model) | Q8_0 | qwen2.5-0.5b-instruct-q8_0.gguf | ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e |
| L | LFM2.5-350M (LiquidAI) | BF16 | LFM2.5-350M-BF16.gguf | 8da576155e67ae093f49e4ebf638c025a04c0d28d5ec42bd28617ca18a52539d (**dropped, see below**) |

## 1. Full-speed mode (4 cores, 1.2 GHz): `benchmark.py --report --out`

| Model | Score (/100) | Decode tok/s | Prefill tok/s | TTFT (s) | Load time (s) | Peak RSS (MB) | Total wall time (s) | Items timed out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 52.2 | 8.40 | 14.11 | 2.56 | 4.60 | 987.4 | 379.39 | 0 |
| H | 48.5 | 7.35 | 11.11 | 3.24 | 4.59 | 989.5 | 455.63 | 0 |
| I | 51.8 | 5.87 | 10.54 | 3.46 | 4.59 | 993.9 | 501.84 | 0 |
| J | 51.5 | 8.19 | 12.57 | 2.88 | 4.08 | 997.4 | 407.27 | 0 |
| K | 50.9 | 3.91 | 7.28 | 3.60 | 5.09 | 1020.0 | 747.44 | 0 |
| C | 45.1 | 9.19 | 13.73 | 2.42 | 3.08 | 847.2 | 345.19 | 0 |
| M | 43.2 | 9.18 | 13.83 | 2.40 | 6.62 | 1004.2 | 347.28 | 0 |
| N | 43.8 | 4.65 | 11.76 | 2.69 | 3.57 | 1026.8 | 464.53 | 0 |
| D | 14.8 | 5.11 | 7.78 | 4.05 | 2.56 | 471.0 | 681.47 | 0 |
| E | 14.8 | 5.20 | 7.79 | 4.06 | 6.23 | 471.0 | 681.29 | 0 |
| F | 23.7 | 0.16 | 3.76 | 14.07 | 13.21 | 620.8 | 5260.07 | 0 |
| G | 47.0 | 1.34 | 2.04 | 131.23 | 8.14 | 1602.3 | 3577.06 | 5 |
| P | 51.9 | 5.59 | 9.53 | 3.17 | 7.63 | 963.8 | 522.06 | 0 |
| Lab 1 reference (Qwen2.5-0.5B Q8_0) | 51.4 | 5.40 | | | | | | |
| L | **23.7** | **0.88** | 1.13 | 32.60 | 6.72 | 1006.5 | **3551.97** | **36 (errors)** |

Rows B and C were re-measured on 2026-11-13 with `soc/tests/run_bench.sh full` (4 threads, 1199999 kHz, build b12285-e539c6d08).
Their scores are unchanged (52.2, 45.1) but their speeds are about 3.7x higher than the first run (2.57 and 2.75 tok/s in 1415 s and 1292 s),
which was probably not taken at full speed (its report has no `nproc`). **Rows D to G were run by hand by vinle0 in full-speed mode (their statement); `nproc`, frequency and model hash were not logged, so they cannot be confirmed. Because the unlogged first runs of B and C were 3.7x too slow, treat the D to G speeds with care. Their scores are not affected.**

Rows H to K (with B) are the LFM2.5-350M quantisation sweep, measured 2026-11-13 with `soc/tests/run_bench.sh full` (4 threads,
1199999 kHz, build b12285-e539c6d08, default 60 s `--item-timeout`). Each model was downloaded from Hugging Face, run
and deleted, one at a time. Across Q4_K_M to F16 the score stays between 48.5 and 52.2, so higher precision buys no
accuracy here, and F16 is about twice as slow as Q8_0 (3.91 vs 8.19 tok/s).

Rows M and N are the MNN-Pocket-0.3B Q8_0 and F16 runs, measured the same way on 2026-11-13. Both finish in under 8 minutes with
no errors. Their scores (43.2 and 43.8) sit slightly below the Q4_1 run (C, 45.1), so for this model too a higher precision
buys no accuracy, and F16 decodes at half the speed of Q8_0 (4.65 vs 9.18 tok/s). F16's slowest item took 63.7 s and still
reported no error, so the 60 s `--item-timeout` is not a strict per-item wall-clock cutoff.

**Lab 1 check (row P).** The same model as Lab 1 (Qwen2.5-0.5B-Instruct Q8_0), run with `soc/tests/run_bench.sh full` on 2026-11-13 (`nproc` 4, 1199999 kHz, 4 threads, `llama-server` b12285-e539c6d08, 0 errors, 522 s), scored 51.9 and decoded at 5.59 tok/s (report: `results-t8.json`), against Lab 1's 51.4 and 5.40: +0.5 points and +3.5%. Repeated runs in section 3 reproduced scores exactly and decode speed to within 6%, so this is within noise, even though Lab 1 used an older llama.cpp and the course's prebuilt server.

Row F (Gemma 3 270M) decoded at 0.16 tok/s and took 5260 s (87.7 min), far over the 30 minute limit for the whole run, so it is not usable even though it had no errors.

Row G (Qwen3-0.6B Q4_0) scored 47.0 but took 3577 s (59.6 min), twice the 30 minute limit, and its median TTFT was 131 s. Five HellaSwag items timed out (scored 0, so the score is understated), and 6 of 10 IFEval items returned empty text. Peak RSS of 1602 MB is close to the board's 2 GB.

**Row L (BF16) is dropped: the team decided not to use this model (2026-11-13).** Its section 2 and 3 runs were stopped and do not exist. Its section 1 run is not a usable baseline: 36 of 50 items failed (all 20 HellaSwag and 16 of 20 ARC-Easy, each with a
wall time of 0.00 s) and the run took 59 min. The log does not print the error text. Timeouts are the likely cause,
because the ARC items that did finish took 55.7 to 58.3 s against the 60 s limit, and decode was 0.88 tok/s against
F16's 3.91 for a file of the same size. The Cortex-A53 reports only `fp` and `asimd` (no BF16 arithmetic), and ggml's BF16 dot product has no ARM path,
so a slow scalar fallback is the probable reason (inferred from the source and the speeds, not profiled). Its score of 23.7 is understated because failed items
score 0. No kernel out-of-memory kill occurred (peak RSS 1006 MB).

## 2. MRD mode (CPUs 1-3 offline, CPU 0 at 300 MHz): `llama-cli` decode

Fixed prompt, 32 tokens, greedy, seed 1.

| Model | nproc | scaling_cur_freq (kHz) | Prompt tok/s | Decode tok/s | Load time (s) | Peak RSS (MB) | Meets 0.5 tok/s? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B | 1 | 299999 | 0.9 | 0.6 | | | Yes |
| H | 1 | 299999 | 0.7 | 0.5 | | | Unclear (0.5 rounded) |
| I | 1 | 299999 | 0.7 | 0.5 | | | Unclear (0.5 rounded) |
| J | 1 | 299999 | 0.8 | 0.6 | | | Yes |
| K | 1 | 299999 | 0.8 | 0.5 | | | Unclear (0.5 rounded) |
| C | 1 | 299999 | 0.4 | 0.4 | | | **No** |
| M | 1 | 299999 | 0.9 | 0.7 | | | Yes |
| N | 1 | 299999 | 1.1 | 0.5 | | | Unclear (0.5 rounded) |
| L | | | | | | | Not measured (dropped, see section 1) |

Issue estimate: 0.3 to 0.45 tok/s. Prompt used: "The three primary colors are". Measured 2026-11-12 on the board with `soc/tests/decode_test.sh mrd`, which runs `llama-cli -t 1 -n 32 --temp 0 --seed 1 -st`.

- Tok/s come from llama-cli's own summary line, which prints one decimal only, so 0.5 cannot be told from 0.46 or 0.54, which matters against a target of "> 0.5". Rerun with more digits if that decides a choice. B's reply text is identical to its full-speed run (same SHA-256), so the decode is deterministic across modes.
- Load time and peak RSS were not recorded by the decode test, so those cells are blank. Rows H to K were measured 2026-11-13 by the same script.
- The board's `llama-cli` is build b10797-d80e77157 while its `llama-server` is b12285-e539c6d08, so these numbers come from a different build than sections 1 and 3.

## 3. Full-speed mode (4 cores): benchmark with raised `--item-timeout`

| Model | `--item-timeout` (s) | Score (/100) | Decode tok/s | Prefill tok/s | Total wall time (s) | Finished within 30 min? | Where it stopped (if not) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B | 300 | 52.2 | 8.40 | 14.11 | 379.39 | Yes (6.3 min) | - |
| H | 300 | 48.5 | 7.33 | 11.14 | 455.08 | Yes (7.6 min) | - |
| I | 300 | 51.8 | 5.55 | 10.46 | 512.02 | Yes (8.5 min) | - |
| J | 300 | 51.5 | 8.07 | 12.51 | 410.11 | Yes (6.8 min) | - |
| K | 300 | 50.9 | 3.95 | 7.10 | 758.38 | Yes (12.6 min) | - (slowest item 61.2 s) |
| C | 300 | 45.1 | 9.19 | 13.73 | 345.19 | Yes (5.8 min) | - |
| M | 300 | 43.2 | 9.19 | 13.83 | 344.64 | Yes (5.7 min) | - |
| N | 300 | 43.8 | 4.63 | 11.72 | 466.01 | Yes (7.8 min) | - |
| L | 300 | Not recorded | - | - | - | **No** (default-timeout run took 59 min) | Dropped, rerun stopped by hand (see section 1) |

Measured 2026-11-13 on 4 cores at 1199999 kHz with `soc/tests/run_bench.sh full <model> --item-timeout 300`. Rows B and C are also their section 1 runs (their slowest item took 35.6 s and 35.5 s, under the 60 s default).
Every other row is an independent second run of the same model, taken minutes to hours after its section 1 run. Scores are identical to section 1 and decode speed is within 6%, so the benchmark reproduces well.
None of the runs had an item error, so a raised timeout changes nothing for them. The only run near the 60 s limit was K (slowest item 61.2 s, still no error).

## 4. Which model to use

Models with all three sections measured: B, H, I, J, K (LFM2.5-350M) and C, M, N (MNN-Pocket-0.3B), plus the baseline model P (Qwen2.5-0.5B). SmolLM2, Gemma 3 and Qwen3 (D to G) are left out: each either scored far lower (14.8 and 23.7) or took about 60 minutes or more (G, F), and they have no MRD or raised-timeout rows. BF16 (L) is out: it failed 36 of 50 items.

**The comparison is score against MRD prefill rate and MRD decode rate.** The grader runs in MRD mode only (1 CPU, 300 MHz), and 40 of the 50 benchmark items generate a single token (PR #66), so graded time is mostly prefill. A model is dominated if another has at least its score and at least both rates. An earlier version of this section summed decode tok/s over sections 1 to 3; that sum was dominated by the full-speed runs, which the grader never uses, so it was dropped (review of PR #50).

> **Best score: B, LFM2.5-350M Q4_K_M, 52.2 / 100**
>
> **Best MRD prefill: N, MNN-Pocket-0.3B F16, 1.1 tok/s**
>
> **Best MRD decode: M, MNN-Pocket-0.3B Q8_0, 0.7 tok/s (`llama-cli`; 0.64 by `llama-bench`)**

| Model | Score (/100) | MRD prefill (tok/s) | MRD decode (tok/s) | Meets 0.5 tok/s in MRD? | MRD rate source |
| --- | ---: | ---: | ---: | --- | --- |
| B, LFM2.5 Q4_K_M | **52.2** | 0.9 | 0.6 | Yes | `llama-cli`, section 2 |
| H, LFM2.5 Q5_K_M | 48.5 | 0.7 | 0.5 | Unclear | `llama-cli`, section 2 |
| I, LFM2.5 Q6_K | 51.8 | 0.7 | 0.5 | Unclear | `llama-cli`, section 2 |
| J, LFM2.5 Q8_0 | 51.5 | 0.8 | 0.6 | Yes | `llama-cli`, section 2 |
| K, LFM2.5 F16 | 50.9 | 0.8 | 0.5 | Unclear | `llama-cli`, section 2 |
| C, MNN Q4_1 | 45.1 | 0.4 | 0.4 | **No** | `llama-cli`, section 2 |
| M, MNN Q8_0 | 43.2 | 0.9 | **0.7** | Yes | `llama-cli`, section 2 |
| N, MNN F16 | 43.8 | **1.1** | 0.5 | Unclear | `llama-cli`, section 2 |
| P, Qwen2.5-0.5B Q8_0 (baseline) | 51.9 | 0.58 | 0.40 | **No** | `llama-bench` pp64/tg32, PR #66 |

M measured by `llama-bench` in the same way as P: 0.82 prefill and 0.64 decode tok/s. The two tools differ by about 10% on M (`llama-cli` 0.9 and 0.7), so compare P with M on the `llama-bench` numbers, and the other rows with each other on the `llama-cli` numbers.

Reading it:

- **Not dominated: B, M and N.** B has the best score, M the best decode, N the best prefill. J, H, I, K and C are each beaten by B on score and on both rates (J ties B on decode).
- **M against the baseline P:** M is faster in MRD (0.82 against 0.58 prefill, 0.64 against 0.40 decode) and meets the 0.5 tok/s target where P does not, but scores 8.7 points lower (43.2 against 51.9). P is also beaten by B on all three, even after allowing for the tool difference.
- **M against B:** B scores 9 points higher (52.2 against 43.2) and has the same prefill rate. M's lead is 0.1 tok/s of decode (0.7 against 0.6), which is within the rounding of one decimal. On this metric the case for M over B rests on that difference and on the team decision.
- **Noise.** The benchmark has 50 items, so a gap of one or two points (52.2 against 51.8 against 51.5) is within a single item. MRD rates in the `llama-cli` rows have one decimal, so 0.5 cannot be told from 0.46 or 0.54; rerun those with `llama-bench` before choosing between the "Unclear" rows.
- **Decision (team, 2026-11-13): M (MNN-Pocket-0.3B Q8_0) is the model to profile with llama.cpp.** Section 5 is that profile. Whether M is also the model to submit is not decided here: PLAN 4.1 and `submission.json` still name Qwen2.5-0.5B.

## 5. Profile of model M (gprof)

**How it was measured.** `llama-cli` was cross-compiled from commit 3eec89e37 (build 12304) with the lab recipe: fresh build directory, `ultra96_toolchain.cmake`, `-DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-pg -DCMAKE_CXX_FLAGS=-pg -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF`, then `make llama-cli` (this repo only defines that target when the server component is built, so `-DLLAMA_BUILD_SERVER=OFF` fails). It ran on the board in `~/prof_llama` with model M (SHA-256 matches the Models table) in **MRD mode: `nproc` 1, CPU 0 at 299999 kHz** (checked before and after the run), single thread:

```
./llama-cli -m MNN-Pocket-0.3B-Instruct-Q8_0.gguf -t 1 -tb 1 -st -p "Describe a system-on-chip in two sentences."
gprof llama-cli gmon.out > llama.perf
```

The run took 149 s wall time and reported prompt 0.8 tok/s and generation 0.6 tok/s, close to section 2's 0.9 and 0.7 for the plain build. gprof sampled 119.11 s. The raw output is `~/prof_llama/llama.perf` on the board (19385 lines). An earlier full-speed run (1 thread, 1199999 kHz) is kept there as `llama.perf.1200mhz`; its ranking is the same (dot product 90.1%), so the profile does not depend on the clock. The previous lab `llama-cli` is kept as `llama-cli.lab-prev`.

### Where the time goes and what to target (flat profile, 119.11 s)

| Priority | Share | Function | File | Why |
| --- | ---: | --- | --- | --- |
| 1 | **91.9%** (109.52 s) | `ggml_vec_dot_q8_0_q8_0`, 22,820,736 calls | `ggml/src/ggml-cpu/arch/arm/quants.c:1153` | Single hot spot, narrow interface (`n`, weight row, activation row, one float out), one caller |
| 1 | 1.5% (1.80 s) | `ggml_compute_forward_mul_mat` self (loop and glue) | `ggml/src/ggml-cpu/ggml-cpu.c:1264`, one-chunk loop `:1174` | Feeds the dot product; an accelerator hook goes here if it should take several rows or whole matrices per call |
| 2 | 2.7% (3.23 s) | `ggml_compute_forward_flash_attn_ext` 2.30 s + `ggml_vec_dot_f16_f32` 0.93 s | `ggml/src/ggml-cpu/ops.cpp:9569` | Attention over the KV cache; grows with context length |
| 3 | 1.3% (1.53 s) | `ggml_vec_swiglu_f32` 0.59 s, `rms_norm_mul_fused` 0.41 s, `quantize_row_q8_0` 0.34 s, RoPE, add, set_rows | `ggml/src/ggml-cpu/` | Small; only worth it after 1 and 2 |
| - | 1.6% (1.96 s) | Start-up: `llama_vocab::impl::load`, `gguf_reader`, hash tables (3 model-load calls) | `src/llama-vocab.cpp`, `common/` | One-time cost, not part of tok/s |
| - | 0.9% (1.09 s) | Everything else (sampling, small helpers) | - | - |

### Bottlenecks

1. **One function is the whole problem.** `ggml_vec_dot_q8_0_q8_0` is 91.9% of all time, and its only caller is `ggml_compute_forward_mul_mat` (97.6% inclusive). Every linear layer (Q/K/V/O projections, FFN up/gate/down, output head) goes through it, at roughly 300,000 calls per token. That is the function to move into hardware.
2. **It is likely compute-bound on this CPU (not measured).** The board reports only `fp asimd aes pmull sha1 sha2 crc32` (no `dotprod`, no `i8mm`), so the build takes the `ggml_vdotq_s32` fallback in `ggml/src/ggml-cpu/ggml-cpu-impl.h:310` (`vmull_s8` + `vpaddlq_s16` per 16 values) and the single-row path (`nrc == 1`), with no 2-row `i8mm` kernel. Each call reads one row of Q8_0 weights once and does 32 multiply-adds per block, so the same weights are streamed from DDR every token. Memory bandwidth was not measured, so memory-bound is not ruled out.
3. **The rest is small.** Attention is 2.7% at this prompt length, but it grows with context (KV cache reads), so re-check at long prompts. Everything else together is about 8%, a fifth of it start-up cost that does not scale with generated tokens.
4. **Amdahl's limit.** With the dot product at 91.9%, making it 4x faster gives about 3.2x overall, 8x gives 5.1x, and even an infinitely fast dot product gives only about 12x, because the other 8.1% remains. Once the dot product is accelerated, attention, `mul_mat` glue and SwiGLU are the next targets, in that order.

### Call stack (function-level, with share of time)

```mermaid
flowchart TD
    A["llama-cli main()<br/>tools/cli/main.cpp:3"] --> B["server_run()<br/>tools/server/server.cpp:738<br/>(llama-cli runs the server in-process)"]
    B --> C["server_queue::start_loop() -> update_slots()<br/>tools/server/server-context.cpp:3557"]
    C --> D["server_context_impl::decode()<br/>server-context.cpp:4681"]
    D --> E["llama_context::decode()<br/>src/llama-context.cpp:2162 (97.9%)"]
    E --> F["llama_context::process_ubatch() :1839"]
    F --> G["llama_context::graph_compute() :3154"]
    G --> H["ggml_backend_sched_graph_compute_async()<br/>ggml/src/ggml-backend.cpp:2467"]
    H --> I["ggml_backend_cpu_graph_compute()<br/>ggml/src/ggml-cpu/ggml-cpu.cpp:170"]
    I --> J["ggml_graph_compute() ggml-cpu.c:3416<br/>ggml_graph_compute_thread() :3126<br/>ggml_compute_forward() :1760"]
    J --> K["ggml_compute_forward_mul_mat()<br/>ggml-cpu.c:1264 (97.6% incl, 1.5% self)<br/>mul_mat_one_chunk() :1174 inlined"]
    K ==> L["ggml_vec_dot_q8_0_q8_0()<br/>ggml/src/ggml-cpu/arch/arm/quants.c:1153<br/>91.9% self - TARGET 1"]
    J --> M["ggml_compute_forward_flash_attn_ext()<br/>ggml/src/ggml-cpu/ops.cpp:9569 (2.7%)<br/>TARGET 2"]
    M --> N["ggml_vec_dot_f16_f32() 0.8%"]
    J --> O["swiglu / rms_norm / rope / add / quantize_row_q8_0<br/>1.3% total - TARGET 3"]
    style L fill:#d33,color:#fff,stroke:#800
    style M fill:#e90,color:#000
    style O fill:#ec6,color:#000
```

### Caveats

- **One short run.** A single prompt of a few dozen tokens: prompt processing and decode are not separated (gprof has no phases). The weight-bound dot product should dominate decode even more than it does here, but a long prompt would shift some time to attention and to matrix-matrix work.
- **gprof limits.** `-pg` instruments only code compiled here, so libc time (`memcpy` and similar) is not in the flat profile, and wall time (149 s) is above the sampled 119.11 s. `ggml_compute_forward()` is inlined, so the call graph shows `mul_mat` as the parent of `flash_attn_ext` and shows recursion (`64+12608`); the inclusive times of the `server_*` wrappers do not add up either. Rely on the flat profile for shares and on the source for the real call order above.
- **Build.** The profiling binary is build 12304 (3eec89e37); the decode numbers in section 2 came from the board's older `llama-cli` b10797 and the benchmark from `llama-server` b12285, so absolute tok/s are not comparable across them.

## Targets

| Requirement | Target | Source |
| --- | --- | --- |
| Decode speed | > 0.5 tok/s | MRD |
| Benchmark score | > 20.0 | MRD |
| Whole benchmark run | <= 30 min | course spec |
| Item timeout (default) | 60 s, scores 0 | harness |
