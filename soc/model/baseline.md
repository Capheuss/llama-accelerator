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
| A | Qwen3.5-0.8B (axteam GGUF) | Q4_K_M | Qwen3.5-0.8B-Q4_K_M.gguf | |
| B | LFM2.5-350M (LiquidAI) | Q4_K_M | LFM2.5-350M-Q4_K_M.gguf | |
| C | | | | |

## 1. Full-speed mode (4 cores, 1.2 GHz): `benchmark.py --report --out`

| Model | Score (/100) | Decode tok/s | Prefill tok/s | TTFT (s) | Load time (s) | Peak RSS (MB) | Total wall time (s) | Items timed out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 19.3 | invalid | 3.88 | - | 27.91 | 1684.6 | 1298.13 | 2 (+20 refused) |
| B | 52.2 | 2.57 | 3.58 | 10.02 | 5.61 | 988.3 | 1415.39 | 0 |
| C | | | | | | | | |
| Lab 1 reference (Qwen2.5-0.5B Q8_0) | 51.4 | 5.40 | | | | | | |

Row A is preliminary: mode, nproc and frequency were not recorded, the server stopped after 28 of 50 items, and decode tok/s is a placeholder. See section 4. Redo the run before using it.

Lab 1 check: score and decode tok/s within noise of 51.4 and 5.40, or explain the difference here:

## 2. MRD mode (CPUs 1-3 offline, CPU 0 at 300 MHz): `llama-cli` decode

Fixed prompt, 32 tokens, greedy, seed 1.

| Model | nproc | scaling_cur_freq (kHz) | Prompt tok/s | Decode tok/s | Load time (s) | Peak RSS (MB) | Meets 0.5 tok/s? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | | | | | | | |
| B | | | | | | | |
| C | | | | | | | |

Issue estimate: 0.3 to 0.45 tok/s. Prompt used:

## 3. MRD mode: benchmark with raised `--item-timeout`

| Model | `--item-timeout` (s) | Score (/100) | Decode tok/s | Prefill tok/s | Total wall time (s) | Finished within 30 min? | Where it stopped (if not) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| A | | | | | | | |
| B | | | | | | | |
| C | | | | | | | |

## Targets

| Requirement | Target | Source |
| --- | --- | --- |
| Decode speed | > 0.5 tok/s | MRD |
| Benchmark score | > 20.0 | MRD |
| Whole benchmark run | <= 30 min | course spec |
| Item timeout (default) | 60 s, scores 0 | harness |

## 4. Recorded runs

Source: `results-t1.json` (repo root), run 2026-11-11 23:45, split `public`, llama.cpp build `b12285-e539c6d08`.

### Model A: Qwen3.5-0.8B Q4_K_M (axteam)

Mode (full-speed or MRD): **not recorded, fill in.** nproc: __ ; scaling_cur_freq: __ kHz. Model SHA-256: __

| Metric | Value | Notes |
| --- | ---: | --- |
| Score (/100) | 19.3 | 9.67 / 50 points. Below the > 20.0 target |
| HellaSwag (n=20) | 23.4 % (argmax acc 45.0 %) | 0 errors |
| ARC-Easy (n=20) | 25.0 % (argmax acc 30.0 %) | 12 errors |
| IFEval (n=10) | 0.0 % | 10 errors |
| Items with errors | 22 of 50 | 2 timeouts, 20 connection refused |
| Decode tok/s | invalid | JSON shows 1000000.0 (placeholder), only 28 tokens generated |
| Prefill tok/s | 3.88 | |
| TTFT median / p95 | - | not computed |
| Load time (s) | 27.91 | |
| Peak RSS (MB) | 1684.6 | board has 2 GB |
| Total wall time (s) | 1298.13 | about 21.6 min |
| Requests / prompt tokens / generated tokens | 28 / 2759 / 28 | |
| n_ctx / slots | 27136 / 4 | |

Notes:
- Only 28 requests completed. After the 2 timeouts, the server refused connections for the remaining 20 items, so it probably crashed. Peak RSS of 1.68 GB points at running out of memory, but check `dmesg` or the server log to confirm.
- The score and decode speed are not a valid baseline until the run completes with 0 errors.
- Likely fixes to try: smaller `--ctx-size` (n_ctx 27136 is large), fewer slots (`--server-args="-np 1"`), and a raised `--item-timeout`.
