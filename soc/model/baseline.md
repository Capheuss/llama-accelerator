# CPU-only baseline (issue #1)

Fill every cell. Mark each number measured (M) or estimated (E). Attach the benchmark JSON and `llama-cli` output for each row.

## Run metadata (one per row, copy into the row notes)

| Field | Value |
| --- | --- |
| llama.cpp commit hash | |
| cmake command | see `soc/README.md` |
| Board / date / who ran it | |

## Models

| ID | Model | Quant | File | SHA-256 |
| --- | --- | --- | --- | --- |
| B | LFM2.5-350M (LiquidAI) | Q4_K_M | LFM2.5-350M-Q4_K_M.gguf | |
| C | MNN-Pocket-0.3B-Instruct (taobao-mnn) | Q4_1 | MNN-Pocket-0.3B-Instruct-Q4_1.gguf | |
| D | SmolLM2-135M-Instruct | Q8_0 | SmolLM2-135M-Instruct-Q8_0.gguf | |
| E | SmolLM2-135M-Instruct (second run) | Q8_0 | SmolLM2-135M-Instruct-Q8_0.gguf | |
| F | Gemma 3 270M IT | Q8_0 | gemma-3-270m-it-Q8_0.gguf | |
| G | Qwen3-0.6B | Q4_0 | Qwen3-0.6B-Q4_0.gguf | |

## 1. Full-speed mode (4 cores, 1.2 GHz): `benchmark.py --report --out`

| Model | Score (/100) | Decode tok/s | Prefill tok/s | TTFT (s) | Load time (s) | Peak RSS (MB) | Total wall time (s) | Items timed out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 52.2 | 8.40 | 14.11 | 2.56 | 4.60 | 987.4 | 379.39 | 0 |
| C | 45.1 | 9.19 | 13.73 | 2.42 | 3.08 | 847.2 | 345.19 | 0 |
| D | 14.8 | 5.11 | 7.78 | 4.05 | 2.56 | 471.0 | 681.47 | 0 |
| E | 14.8 | 5.20 | 7.79 | 4.06 | 6.23 | 471.0 | 681.29 | 0 |
| F | 23.7 | 0.16 | 3.76 | 14.07 | 13.21 | 620.8 | 5260.07 | 0 |
| G | 47.0 | 1.34 | 2.04 | 131.23 | 8.14 | 1602.3 | 3577.06 | 5 |
| Lab 1 reference (Qwen2.5-0.5B Q8_0) | 51.4 | 5.40 | | | | | | |

Rows B and C were re-measured on 2026-11-13 with `soc/tests/run_bench.sh full`, which records the conditions
(`nproc` 4, 1199999 kHz, 4 threads, build b12285-e539c6d08). Their **scores are unchanged** (52.2 and 45.1) but
their speeds are about 3.7x higher than the first run, which reported 2.57 and 2.75 tok/s in 1415 s and 1292 s.
The first run's report does not record `nproc`, and 3.7x is about the 4-core to 1-core ratio, so it was most
likely not taken at full speed. The superseded numbers are kept here for the record. **Rows D to G were produced
the same unlogged way, so their speed columns are suspect in the same manner; their scores are not affected.**

Row F (Gemma 3 270M) decoded at 0.16 tok/s and took 5260 s (87.7 min), far over the 30 minute limit for the whole run, so it is not usable even though it had no errors.

Row G (Qwen3-0.6B Q4_0) scored 47.0 but took 3577 s (59.6 min), twice the 30 minute limit, and its median TTFT was 131 s. Five HellaSwag items timed out (scored 0, so the score is understated), and 6 of 10 IFEval items returned empty text. Peak RSS of 1602 MB is close to the board's 2 GB.

Lab 1 check: score and decode tok/s within noise of 51.4 and 5.40, or explain the difference here:

## 2. MRD mode (CPUs 1-3 offline, CPU 0 at 300 MHz): `llama-cli` decode

Fixed prompt, 32 tokens, greedy, seed 1.

| Model | nproc | scaling_cur_freq (kHz) | Prompt tok/s | Decode tok/s | Load time (s) | Peak RSS (MB) | Meets 0.5 tok/s? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B | 1 | 299999 | 0.9 | 0.6 | | | Yes |
| C | 1 | 299999 | 0.4 | 0.4 | | | **No** |
| D | | | | | | | |

Issue estimate: 0.3 to 0.45 tok/s. Prompt used: "The three primary colors are". Measured 2026-11-12 on the board with `soc/tests/decode_test.sh mrd`, which runs `llama-cli -t 1 -n 32 --temp 0 --seed 1 -st`.

- Tok/s come from llama-cli's own summary line, which prints one decimal only. B's reply text is identical to its full-speed run (same SHA-256), so the decode is deterministic across modes.
- Load time and peak RSS were not recorded by the decode test, so those cells are blank.
- B measured above the issue's estimate (0.6 vs 0.3 to 0.45); C is below the 0.5 tok/s target.
- The board's `llama-cli` is build b10797-d80e77157 while its `llama-server` is b12285-e539c6d08, so these decode numbers come from a different build than the benchmark rows.

## 3. Full-speed mode (4 cores): benchmark with raised `--item-timeout`

| Model | `--item-timeout` (s) | Score (/100) | Decode tok/s | Prefill tok/s | Total wall time (s) | Finished within 30 min? | Where it stopped (if not) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B | 300 | 52.2 | 8.40 | 14.11 | 379.39 | Yes (6.3 min) | - |
| C | 300 | 45.1 | 9.19 | 13.73 | 345.19 | Yes (5.8 min) | - |

Measured 2026-11-13 on 4 cores at 1199999 kHz with `soc/tests/run_bench.sh full <model> --item-timeout 300`.
For B and C the raised timeout changes nothing and these rows are also the section 1 measurement: the slowest
single item took 35.6 s (B) and 35.5 s (C), so no item reaches even the default 60 s cutoff.

## Targets

| Requirement | Target | Source |
| --- | --- | --- |
| Decode speed | > 0.5 tok/s | MRD |
| Benchmark score | > 20.0 | MRD |
| Whole benchmark run | <= 30 min | course spec |
| Item timeout (default) | 60 s, scores 0 | harness |
