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

## 1. Full-speed mode (4 cores, 1.2 GHz): `benchmark.py --report --out`

| Model | Score (/100) | Decode tok/s | Prefill tok/s | TTFT (s) | Load time (s) | Peak RSS (MB) | Total wall time (s) | Items timed out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 52.2 | 2.57 | 3.58 | 10.02 | 5.61 | 988.3 | 1415.39 | 0 |
| C | 45.1 | 2.75 | 3.52 | 9.48 | 3.59 | 846.4 | 1292.54 | 0 |
| D | 14.8 | 5.11 | 7.78 | 4.05 | 2.56 | 471.0 | 681.47 | 0 |
| E | 14.8 | 5.20 | 7.79 | 4.06 | 6.23 | 471.0 | 681.29 | 0 |
| F | 23.7 | 0.16 | 3.76 | 14.07 | 13.21 | 620.8 | 5260.07 | 0 |
| Lab 1 reference (Qwen2.5-0.5B Q8_0) | 51.4 | 5.40 | | | | | | |

Row F (Gemma 3 270M) decoded at 0.16 tok/s and took 5260 s (87.7 min), far over the 30 minute limit for the whole run, so it is not usable even though it had no errors.

Lab 1 check: score and decode tok/s within noise of 51.4 and 5.40, or explain the difference here:

## 2. MRD mode (CPUs 1-3 offline, CPU 0 at 300 MHz): `llama-cli` decode

Fixed prompt, 32 tokens, greedy, seed 1.

| Model | nproc | scaling_cur_freq (kHz) | Prompt tok/s | Decode tok/s | Load time (s) | Peak RSS (MB) | Meets 0.5 tok/s? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B | | | | | | | |
| C | | | | | | | |
| D | | | | | | | |

Issue estimate: 0.3 to 0.45 tok/s. Prompt used:

## 3. MRD mode: benchmark with raised `--item-timeout`

| Model | `--item-timeout` (s) | Score (/100) | Decode tok/s | Prefill tok/s | Total wall time (s) | Finished within 30 min? | Where it stopped (if not) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B | | | | | | | |
| C | | | | | | | |
| D | | | | | | | |

## Targets

| Requirement | Target | Source |
| --- | --- | --- |
| Decode speed | > 0.5 tok/s | MRD |
| Benchmark score | > 20.0 | MRD |
| Whole benchmark run | <= 30 min | course spec |
| Item timeout (default) | 60 s, scores 0 | harness |
