# Product Requirements Document: Edge-LLM SoC

ECE382M.20 Fall 2026, Team 2. **Final version, 2026-12-07.** The final submission runs our one-layer model
gen-L1nm-ow8 on the v4 accelerator and is **graded 23.0 at 1,832.10 tok/s** [M, course results
`results/group-2/049589a83a94.json`]. Statuses and numbers below are final unless marked otherwise.

This document says **what** the product must do and **why**. [PLAN.md](PLAN.md) says how we build it,
and [INTERFACE.md](../soc/docs/INTERFACE.md) fixes the hardware/software contract. Every number carries
a tag:

- **[T]** target: what we commit to reach.
- **[E]** estimate: an inference or calculation.
- **[M]** measured by us, with the source given.

---

## 1. Overview

### 1.1 Scope

The product is a low-power system-on-chip that runs a small large-language model (LLM) at the edge and
can answer chat prompts on the device, without a server. It consists of one Arm Cortex-A53 core, a
custom hardware accelerator for the LLM's dominant computation, and the modified llama.cpp software that
uses it. The market requirements (MRD, section 3.1) target an ASIC in 45 nm or 32/28 nm. We prototype it
on the Ultra96 board (Zynq UltraScale+ ZU3EG consisting of four A53 cores plus FPGA fabric).

On the MRD's processor, one A53 at 300 MHz,
llama.cpp alone decodes **0.4 tok/s** [M, `soc/docs/HAL_ACCEPTANCE.md`, Qwen2.5-0.5B Q8_0], below the
MRD's 0.5, and the course benchmark does not finish within its 1-hour limit (22 of 50 items [M, graded
run of 2026-11-13]). About 89% of the CPU time goes into one operation, the Q8_0 dot product inside
matrix-vector products [M, Lab 1 gprof, one thread at 300 MHz]. The final product contains **the whole model running in the
accelerator, completing one job per token** (embedding, every layer's norms, attention with RoPE and the KV cache, SwiGLU,
the residuals and the logits), while the ARM runs the server, tokenization, sampling and the HAL around it.

In scope:
- the accelerator (HLS to RTL to FPGA bitstream), its interface to the ARM, a small kernel driver that
  owns its memory, and its driver code (the HAL) inside llama.cpp
- the model, served by llama.cpp's `llama-server` and scored by the course benchmark: small models of our
  own, trained for the accelerator's fixed shapes
- verification at every level, from the C golden model to on-board runs
- performance, power, area and timing estimates for the ASIC

Out of scope:
- a custom chip layout, board design or operating system
- changes to the benchmark or the grader

Known limitations the design accepts:
- **Root and our driver are needed.** The accelerator path needs `soc_accel.ko` loaded (the grader loads
  it with the bitstream) and root. Without either, the product still runs, on the CPU only.
- **The board is not the ASIC.** The board's DDR, clocks and FPGA fabric differ from the ASIC. Claims of
  MRD compliance are made in MRD mode on the board (one core at 300 MHz), which is also how the grader
  runs, and backed by a performance model and ASIC synthesis.
- **Accuracy differs slightly.** The accelerator computes in exact fixed point with 16-bit activations and an
  8-bit KV cache, so its tokens can differ from the CPU's floating point. It is bit exact with our golden model,
  and the score is what the accuracy requirement checks (R-F3, R-F4).
- **The model's shapes are fixed in hardware.** The engine is built for width 288, FFN 768, 6 heads of 48,
  context 512, vocabulary up to 4,096 and up to 6 layers (INTERFACE.md section 11). Any other model runs on the CPU.
- **No fallback mid-run.** Once the engine serves a model, the KV cache lives only in the accelerator's memory,
  so a failed token job returns an error instead of continuing on the CPU. It never returns wrong logits.

### 1.2 Acronyms and definitions

| Term | Meaning |
| --- | --- |
| A53 | Arm Cortex-A53, the CPU core in the MRD and on the board |
| ASIC | Application-specific integrated circuit: the costed product |
| AXI, AXI-Lite | Arm on-chip bus protocols. AXI-Lite for registers, AXI for bulk data |
| CMA | Contiguous memory allocator: a Linux pool of physically contiguous memory, 1 GB on our board and the grader's |
| DDR | Main memory, 2 GB on the board |
| GEMV | General matrix-vector product: one weight matrix times one activation vector |
| GGUF | llama.cpp's model file format |
| HAL | Hardware abstraction layer: the code in llama.cpp that drives the accelerator |
| HLS | High-level synthesis: C++ to RTL (Vitis HLS 2022.2) |
| HP port | A high-performance AXI port through which the FPGA fabric reads DDR (128 bits wide) |
| MRD | Market requirements document: the four cost metrics in the course specification |
| MRD mode | The board run as the MRD processor: one core online at 300 MHz. **The grader runs this way** (`-t 1 -tb 1`, one core at 300 MHz [M, 2026-11-12]) |
| Full speed | Four cores at 1.2 GHz: Lab 1's setting, not graded |
| PL / PS | Programmable logic (FPGA fabric) / processing system (the ARM side) |
| Q8_0 | llama.cpp format: blocks of 32 signed 8-bit weights with one 16-bit float scale |
| Q4_0 | The same with 4-bit weights |
| A16, A8 | Activations as 16-bit (A16) or 8-bit (A8, the KV cache) fixed point with a shared exponent per block |
| Engine | The accelerator's whole-model datapath: one job computes one token's logits |
| Iteration | One graded submission (`soc/model/models.md`, `iterations.csv`) |
| tok/s | Tokens per second; the grader reports one throughput figure per run |
| Score | The course benchmark's accuracy score out of 100 (HellaSwag, ARC-Easy, IFEval items) |
| Pareto front | The set of leaderboard submissions not beaten on both speed and score by another |

---

## 2. Product concept and perspective

### 2.1 Concept

A chat-capable model runs in `llama-server`. At model load, the HAL builds the model image once in contiguous
memory that our driver allocates. This memory contains weights in the layout the accelerator streams, plus the norm and
embedding tables. For each token, the HAL starts one engine job; the accelerator runs the whole model from DDR
and writes the logits, and the HAL converts them, picks the greedy token in the same pass and starts the next
token's job before llama.cpp asks for it. Prompt tokens go through the same job, one at a time. If the driver,
the bitstream or a shape is missing, the model runs on the CPU instead.

### 2.2 Product perspective

| Compared with | Relation |
| --- | --- |
| Stock llama.cpp on one A53 at 300 MHz | The baseline and the fallback. With the final model it decodes 73.06 tok/s at score 24.7; the product decodes 1,832.10 tok/s (25.1x) at 23.0 [M, R-F4]. With Qwen2.5-0.5B Q8_0, where the project started, it decodes 0.40 tok/s at score 51.9 and misses the MRD and the grader's time limit; the product is about 4,600x that speed, with our own model (section 4) [M] |
| Stock llama.cpp at full speed (four cores, NEON, 1.2 GHz) | 5.40 tok/s, score 51.4 with Qwen2.5-0.5B [M, Lab 1]. Not the graded configuration, and not measured with the final design |
| Labs 2 and 3 (our earlier accelerator) | One Q8_0 dot product per call, weights copied by the CPU, about 36 cycles per block [M, Lab 2]. This product moves the boundary to the whole model per token, and the hardware reads its weights from DDR itself |
| Other teams' submissions | The leaderboard is a Pareto front of speed against score, with free model choice. A point is useful only if no other submission beats it on both axes. Our two final points, 23.0 at 1,832.10 tok/s and 32.9 at 1,455.21 tok/s, are both on the front, and the first is the fastest passing run of any team [M, course `summary/leaderboard.json`, 2026-12-07] |

### 2.3 Build versus buy

| Component | Decision | Reason |
| --- | --- | --- |
| LLM runtime | Buy: llama.cpp (this repository) | Required by the course; mature and fast on ARM |
| Model | **Build**: our own small models in Q4_0, trained for the engine's shapes and hosted on Hugging Face (gen-L1nm-ow8, one layer; gen-L2nm-ow8, two layers) | Public models fit neither the speed we wanted nor a fixed-shape engine; a small model of ours trades score for speed on the Pareto front |
| CPU, DDR controller, AXI interconnect | Buy: Zynq PS on the board, Arm IP in the ASIC | Standard; the MRD fixes the CPU |
| Arithmetic units | None bought: the accelerator computes in exact fixed point, so it needs no floating-point IP | The logits are converted to floating point on the ARM |
| ASIC memories | Estimated with CACTI; standard cells from NanGate45 (FreePDK45) | Open models of SRAM and cells for the area and power estimate |
| Accelerator (the whole-model engine and its Q4_0 GEMV core) | **Build** (HLS) | No off-the-shelf IP runs our model against our interface |
| HAL in llama.cpp | **Build** | Glue between llama.cpp and our hardware; fallback and validation |
| Kernel driver `soc_accel.ko` | **Build** (small) | Contiguous DMA buffers from CMA and the register window; the grader loads it with the bitstream |
| Verification models, performance and power model | **Build** | Needed for the MRD claims |

### 2.4 Release date and feasibility

Release: the final Classroom 50 submission on **2026-12-10** [fixed by the course], with the presentation on
2026-12-10. **Released 2026-12-07:** Classroom 50 `main` holds the final submission, checked from a fresh clone
with `scripts/check_submission.py --model` and `scripts/submit.sh --check` [M]. Twelve submissions were graded
between 2026-11-12 and 2026-12-07. The first, CPU only, timed out; every accelerated one passed, with a clean
module unload [M, `soc/model/iterations.csv`].

---

## 3. Requirements

Classes: **E** essential (the product fails without it), **D** desirable (it makes the product
competitive), **O** optional (considered and kept, with the reason for its low priority). Priority:
**1** must be done first, **2** next, **3** only if time allows. **Due** is the milestone it had to be met
by: M0 CPU-only pipeline (Nov 13), M1 first accelerated design (Nov 17), M2 model and quantization chosen
(Nov 23), M3 last feature (Nov 29), M4 freeze (Dec 7), M5 final submission and M6 presentation (Dec 10).
**Status** is final, as of 2026-12-07.

### 3.1 MRD metrics (course specification section 2)

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-M1 | Decode speed >= 0.5 tok/s on one A53 at 300 MHz plus accelerators | E | 1 | M1 | MRD performance metric | Board in MRD mode, accelerated build; the graded run | **Met:** graded **1,832.10 tok/s** with gen-L1nm-ow8 and 1,455.21 tok/s with gen-L2nm-ow8, about 3,700x and 2,900x the target [M, graded] |
| R-M2 | Benchmark accuracy score > 20.0 | E | 1 | M1 | MRD performance metric | Course benchmark on the accelerated build | **Met:** graded **23.0** with gen-L1nm-ow8 (+3.0) and 32.9 with gen-L2nm-ow8 (+12.9) [M, graded] |
| R-M3 | Accelerator area <= 0.5 mm^2 in 45 nm or 32/28 nm | E | 1 | M5 | MRD area metric | Genus synthesis in NanGate45 plus CACTI memory models; 28 nm by scaling | **Met:** **0.480 mm²** at 28 nm, 1.230 mm² at 45 nm, for the submitted design [M synthesis and memory models, E 28 nm scaling, `soc/asic/summary_v4_A16Q4_kv8_wq1024.md`]. 4% margin |
| R-M4 | Additional system power for the accelerators < 100 mW | E | 1 | M5 | MRD power metric | Synthesis power with the switching activity of real token jobs, plus memory power | **Met:** **50.9 mW** at 28 nm, 88.5 mW at 45 nm, over real tokens with clock gating [M at 45 nm, E at 28 nm] |
| R-M5 | The costed SoC is one A53 at 300 MHz plus accelerators, in 45 nm or 32/28 nm; the submitted RTL is the costed RTL | E | 1 | M5 | MRD platform | Every MRD claim states the configuration and the design it was made on | **Met:** the ASIC flow ran on the submitted bitstream's HLS source (`llama_accel_v4_A16Q4_kv8_wq1024`); the speed and score are graded in MRD mode |

### 3.2 Submission rules

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-S1 | Submitted through Classroom 50 by 2026-12-10 | E | 1 | M5 | Deadline | `Submit` workflow run, commit on Classroom 50 `main` | **Met:** on Classroom 50 `main` 2026-12-07 [M] |
| R-S2 | Submitted as a modified llama.cpp repository with all modified code, HLS/RTL files, Vivado files, the bitstream (`.bit`) and the hardware handoff (`.hwh`) | E | 1 | M5 | Grading and reproducibility | Clean-clone build; `scripts/check_submission.py` | **Met:** a fresh clone of the final submission cross-builds `llama-server` and passes the submission check [M] |
| R-S3 | A top-level `submission.json` that matches the course schema and names the model (`.gguf` URL pinned to a commit, with its SHA-256) and the bitstream and hwh | E | 1 | M0 | The autograder reads it | Schema and hash checks in `scripts/check_submission.py`; `--model` downloads and hashes | **Met:** every graded submission has a pinned URL; the final names gen-L1nm-ow8 at Hugging Face commit `6fa638c6` |
| R-S4 | All benchmarks complete in one run within **1 hour** (raised from the spec's 30 minutes on 2026-11-12), not counting download and build | E | 1 | M1 | Otherwise no score at all | Timed run on the board in MRD mode; the graded run's wall time | **Met:** 42 s for the final submission [M, graded] |
| R-S5 | The graded design is on `main` of the Classroom 50 repository; other branches are not graded | E | 1 | M5 | Autograder rule | Score on the daily table | **Met** |
| R-S6 | Final presentation slides and the code submitted; slides on Canvas | E | 1 | M6 | Course deliverable | M6 checklist | Code: met. Slides: in progress |
| R-S7 | Individual report rating team members' contributions, on Canvas | E | 1 | M6 | Course deliverable | Each member, by Dec 10 | Each member's own |
| R-S8 | Design reviews and final presentation in class | E | 1 | M6 | Course activity | Calendar | Presentation 2026-12-10 |
| R-S9 | No setup script: the grader loads the bitstream and, if `submission.json` names them, inserts one kernel module and applies one device tree overlay, then runs the benchmark. The module must unload cleanly | E | 1 | M1 | The grader's environment; a leftover module is flagged | Cold start on the board in the grader's order; the graded run reports `module_unloaded_cleanly` | **Met:** a clean unload in every accelerated graded run [M, graded] |
| R-S10 | The product builds from source and serves `llama-server` (not only `llama-cli`) | E | 1 | M1 | The grader builds from our source and the harness launches `llama-server` | Benchmark harness on the board; the graded run | **Met** |
| R-S11 | The server is ready within the harness's 300 s boot limit, including model load and building the model image | E | 1 | M1 | Harness timeout | Server-ready time in the benchmark log | **Met:** 1.7 s for the final submission [M, graded] |

The public harness also times each item out at 60 s. The grader does not enforce that limit, so it is a
target, not a requirement; the final submission's longest item took 0.13 s [M, graded log].

### 3.3 Project activities (course specification section 1)

The specification lists the activities the project must include. Each is a deliverable requirement here.

| ID | Activity | Class | Pri | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| R-A1 | Develop a PRD for the HW/SW implementation | E | 1 | This document | Done |
| R-A2 | Profile LLMs and choose one suitable for basic tasks at the edge | E | 1 | Lab 1; the CPU profile; the model evaluation and our own models (`soc/model/models.md`) | Done: public models (Qwen2.5-0.5B, LFM2.5-350M) and our own graded; final gen-L1nm-ow8 and gen-L2nm-ow8 |
| R-A3 | Profile the software to find bottlenecks and optimize it | E | 1 | The CPU profile; per-job overhead; the CPU's per-token cost around the engine | Done: the token job starts before llama.cpp's bookkeeping, the next token's job is prefetched, and the greedy token is found while the logits are converted |
| R-A4 | Partition the software into ARM and accelerator components | E | 1 | PLAN section 5, INTERFACE.md | Done: the whole model in the PL; server, tokenizer, sampling and HAL on the ARM |
| R-A5 | Verify that the code keeps its target specification | E | 1 | Verification ladder (PLAN section 8) on the final design | Done, repeated per change |
| R-A6 | Synthesize the accelerator to RTL | E | 1 | Vitis HLS: C simulation, synthesis, co-simulation, IP export | Done |
| R-A7 | Prototype the accelerator on the FPGA | E | 1 | Bitstream and on-board engine test | Done: 250 MHz, bit exact on the board |
| R-A8 | Establish communication between software and hardware | E | 1 | INTERFACE.md, the kernel driver, the HAL's device backend | Done |
| R-A9 | Co-verify the HW/SW prototype | E | 1 | Validate mode; the on-board engine test | Done: validate 0 bad tokens; the engine bit exact on the board |
| R-A10 | High-level performance and power model of the SoC | E | 1 | `soc/model/`, the ASIC power estimate | Done |
| R-A11 | Estimate timing, area and power; validate the MRD metrics | E | 1 | `soc/model/final_design.md`, `soc/asic/` | Done: MRD compliance, section 3.1 |
| R-A12 | Integrate, optimize and prototype on the ARM+FPGA board; interface the accelerator to the ARM and optimize the communication | E | 1 | The graded submissions (`soc/model/models.md`) | Done: 1,832.10 tok/s graded |

### 3.4 Functional and quality requirements

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-F1 | The chosen model's compute runs on the accelerator when it is available | E | 1 | M1 | Most CPU time is there [M, Lab 1]; R-M1 needs it offloaded | Token-job counters; `accel_test --engine` | **Met:** the whole model runs on the engine, every token one job, 0 timeouts [M] |
| R-F2 | A missing accelerator part falls back to the CPU; nothing hangs, and a failure never gives wrong results | E | 1 | M1 | The grader runs unattended; a crash scores 0 | Server start without the driver; job timeout and error paths in the HAL's host tests; every graded run | **Partly verified:** a missing driver, bitstream or model shape falls back to the CPU at start-up [M]; the timeout and error paths are covered by host tests with fault injection; every graded run passed and unloaded cleanly. A separate robustness suite (no bitstream, double start, killed mid-job) was not run |
| R-F3 | Accelerator results are bit exact with the golden model, and agree with the CPU closely enough to keep the score | E | 1 | M1 | Accuracy (R-M2) | `SOC_ACCEL=validate` on the board; on-board engine test | **Met:** bit exact with the golden engine at positions 0 to 511, every logit and KV record; validate 0 bad tokens [M] |
| R-F4 | Score with the accelerator within run-to-run noise (about 3 points) of the CPU-only build | E | 1 | M2 | The accelerator must not cost accuracy | Benchmark both builds, same model and seed | **Met:** gen-L1nm-ow8, seed 42, MRD mode on our board: CPU-only build (`GGML_SOC_ACCEL=OFF`, the same source as the final submission) **24.7** at 73.06 tok/s; accelerated **23.0** (graded and on the board). ARC-Easy and IFEval items score the same; the 1.7 points are HellaSwag (9.2% against 5.0%), from the engine's fixed-point numerics [M, 2026-12-07; summary, run log and `benchmark.py` report on the GitHub issue "Final PRD and build/run documentation"] |
| R-F5 | Runs as root with `soc_accel.ko` loaded; without them it runs CPU-only and says why once | E | 1 | M1 | DMA buffers and registers come from the driver | Server start without the driver | **Met** [M] |
| R-F6 | Runtime control by environment variable: `SOC_ACCEL=off\|on\|validate`, `SOC_ACCEL_STRICT=1` for tests; counters printed at exit | E | 2 | M1 | The harness starts `llama-server` itself, so no new command-line flags | HAL host tests | **Met** |
| R-F7 | The CPU-only build (`GGML_SOC_ACCEL=OFF`) is stock llama.cpp | E | 2 | M0 | Clean baseline from the same source | Build and benchmark | **Met:** used for R-F4 |
| R-F8 | Tools run from scripts, so anyone can rebuild everything from a clean clone; each committed bitstream records the commit it was built from | E | 2 | M1 | Reproducibility; three people, one board | `soc/vivado/build.sh` writes `<name>.build.txt`; clean-clone steps in `soc/README.md` | **Met** |

### 3.5 Competitive requirements

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-D1 | Submit a point on the Pareto front of speed against score, in the grader's configuration | D | 1 | M5 | That is how the leaderboard ranks; the grader runs one core at 300 MHz | Daily published scores | **Met.** 23.0 at 1,832.10 tok/s and 32.9 at 1,455.21 tok/s are on the published front, and the first is the fastest passing run of any team; the fastest passing point of any other team is 35.0 at 458.96 tok/s [M, course `summary/leaderboard.json`, 2026-12-07] |
| R-D2 | Weight streaming at the DDR ceiling | D | 1 | M3 | Speed is bound by weight bandwidth; the PL can read 3.84 GB/s [M, DDR reader test] | DDR reader test; on-board engine timing | **Met:** one HP port at 250 MHz reaches the ceiling (3.81 GB/s measured with a GEMV core); the final design reads Q4_0 weights, half the bytes of Q8_0, on a master of their own (HP1) into a FIFO that runs ahead of the GEMVs |
| R-D3 | Result read-back and per-token CPU overhead small against the job time | D | 1 | M3 | The single core is the only CPU; time it spends around a job adds directly to each token | Per-op timers; `benchmark.py` | **Met:** only the logits come back (16 KB, cacheable), converted in one NEON pass that also finds the greedy token; the next token's job starts before llama.cpp asks for it |
| R-D4 | At full speed (four cores), beat the CPU on decode at equal score | D | 3 | n/a | Lab 1's setting; not graded | Benchmark, accelerated against CPU-only, full speed | **Dropped:** the grader runs one core at 300 MHz, so only MRD mode was measured |

### 3.6 Optional requirements, with the reason for their priority

| ID | Requirement | Class | Pri | Reason | Outcome |
| --- | --- | --- | --- | --- | --- |
| R-O1 | Q4_0 weights | O | 2 | Up to about 1.9x the bandwidth-limited speed [E], but accuracy must be measured and it needs a new core | **Taken:** the final design is Q4_0 |
| R-O2 | Accelerate other operations (attention, norms, whole layers) | O | 3 | Taken only if a profile of the accelerated system shows the CPU's remaining work bounding the speed | **Taken:** it did, and the whole model moved into the PL |
| R-O3 | Several activation vectors per job (prompt batches) | O | 3 | Needs more on-chip memory (area, R-M3); the benchmark is decode-bound | Not done: one vector per job |
| R-O4 | A larger model for a high-score point | O | 3 | Needs speed headroom, a larger engine and more area | Not done: the engine's shapes are fixed (section 1.1) |
| R-O5 | Interrupt-driven completion | O | 3 | Polling costs nothing on a single-threaded server waiting for the result, and each interrupt adds a system call per job | Not done: the HAL polls |
| R-O6 | A hybrid split of work between CPU threads and the accelerator | O | 3 | The grader gives one core, which is busy driving the accelerator | Not done |
| R-O7 | Our own GGUF (own model or quantization, hosted publicly) | O | 3 | Allowed by the schema, but one more artifact to build, host and hash; only if it gives a better Pareto point | **Taken:** the final models are ours |
| R-O8 | Hardware cycle counter in the accelerator | O | 3 | Software times jobs with the ARM's generic timer | Not done |
| R-O9 | Address translation in hardware (chunk table, `XLATE`) | O | 3 | The model image and KV cache are each one physically contiguous driver buffer | Not done |

---

## 4. Performance requirements

| Quantity | Requirement | Final | Source |
| --- | --- | --- | --- |
| Graded throughput | Highest on the Pareto front at the chosen score [T, R-D1] | **1,832.10 tok/s at 23.0** (gen-L1nm-ow8, the final submission); **1,455.21 tok/s at 32.9** (gen-L2nm-ow8, same hardware); both on the front [M] | Course results `results/group-2/049589a83a94.json`, `results/group-2/b853d3e187d0.json` |
| Decode speed, MRD mode | >= 0.5 tok/s [T, R-M1] | As above; the engine takes 571.6 us + 0.393 us x position a token with gen-L2nm-ow8 [M, `accel_test --engine`] | On-board engine test |
| Accuracy score | > 20.0 [T, R-M2]; within noise of CPU-only [T, R-F4] | 23.0 (HellaSwag 1/20, ARC-Easy 3/20, IFEval 7.5/10) and 32.9; CPU-only with gen-L1nm-ow8 24.7 [M] | Graded runs; R-F4 |
| Speed-up over CPU-only, same model | As high as possible [T] | **25.1x** graded (1,832.10 against 73.06 tok/s); 22.2x on the board (1,625.31) [M] | CPU-only run on our board, MRD (R-F4) |
| Speed-up over the starting point: CPU-only Qwen2.5-0.5B Q8_0, MRD | As high as possible [T] | **About 4,600x** decode (1,832.10 against 0.40 tok/s) at a score of 23.0 against 51.9; about 3,600x (1,455.21) at 32.9 with gen-L2nm-ow8 [M]. Not like for like: the model changed as well as the hardware, since the model was one of the levers we used, and the 0.40 tok/s is `llama-bench` (32 tokens), because the CPU-only benchmark with that model cannot finish within the hour (22 of 50 items) | `soc/model/baseline.md` (MRD baseline); graded runs |
| Benchmark run time | <= 1 hour whole run [T, R-S4] | 42 s [M] | Graded run |
| Server start-up | <= 300 s including model load and building the model image [T, R-S11] | 1.7 s [M] | Graded run log |
| Accelerator area | <= 0.5 mm^2 [T, R-M3] | **0.480 mm²** at 28 nm, 1.230 mm² at 45 nm [M, E for 28 nm]; FPGA: 56,004 LUT, 42,148 FF, 192 DSP, 47 BRAM tiles [M, post-route] | `soc/asic/`, `soc/overlay/llama_accel_v4_A16Q4_kv8_wq1024.build.txt` |
| Accelerator power | < 100 mW additional [T, R-M4] | **50.9 mW** at 28 nm, 88.5 mW at 45 nm; 28.0 uJ a token at 28 nm [M at 45 nm, E at 28 nm] | `soc/asic/summary_v4_A16Q4_kv8_wq1024.md` |
| Accelerator clock | Highest that closes timing [T] | 250 MHz on the FPGA, WNS +0.083 ns [M, post-route]; ASIC timing met at 250 MHz with +0.52 ns slack at 45 nm [M] | `.build.txt`, `soc/asic/` |
| Numerical agreement | Bit exact with the golden model [T, R-F3] | Bit exact at positions 0 to 511, every logit and KV record; validate 0 bad tokens [M] | On-board engine test; validate mode |

Speed numbers are graded in MRD mode or measured on the board in the stated mode.

---

## 5. Design

Details in PLAN sections 5 and 6, INTERFACE.md section 11 and `soc/model/final_design.md`. This section shows
the components and how each is tested. The diagrams are drawn by `figures/make_prd_figures.py`.

### 5.1 System block diagram

![Memory flow for one decoded token: the A53 and the v4 engine share driver-allocated DDR buffers](figures/system_memory_flow.png)

The accelerator's data path, one job per token:

![The v4 engine's fixed-point data path: embedding, the transformer layers and the output projection around one shared Q4_0 x A16 GEMV fed by the weight reader](figures/accelerator_datapath.png)

Its area by block at 28 nm (`soc/asic/`; the 45 nm figure is beside it):

![v4 A16Q4 with the A8 KV cache and a 1,024-beat FIFO: area by block, 28 nm](../soc/asic/area_breakdown_v4_A16Q4_kv8_wq1024_28nm.png)

| Component | Function | Tested by |
| --- | --- | --- |
| Engine sequencer and element work | One token through the whole model a job: embedding, RMSNorm, RoPE, attention with softmax over the KV cache, SwiGLU, residuals, logits | C simulation and co-simulation against the golden engine; `accel_test --engine` on the board, bit exact at positions 0 to 511 |
| Q4_0 x A16 GEMV core | Every matrix-vector product of the token in exact fixed point, results handed straight to the next step's element work | C simulation against the golden GEMV and every A16 vector file; co-simulation |
| Weight reader and FIFO (`m_axi_gmemw`, HP1) | Streams every GEMV's weights in order ahead of the core, on a port of its own | Co-simulation; board timing of the engine |
| Data master (`m_axi_gmem`, HP0) | Model header, norm weights, embedding row, A8 KV cache reads and writes, logits | Co-simulation with AXI memory models; on-board engine test |
| Register file (AXI-Lite) | Job parameters, start, completion, return code, identity and capabilities (design, engine, A8 KV) | Generated-header check after every synthesis; on-board probe |
| Kernel driver `soc_accel.ko` | Contiguous DMA buffers from CMA (model image, KV cache, logits), the register window, safe release | Driver tests and repeated load and unload on the board; every graded run |

### 5.2 Software architecture and HW/SW scheduling

![The software path for one token: llama-server, llama_decode in engine mode, the engine token job, the HAL's completion and the streamed response, with the HAL's optimizations](figures/software_flow.png)

How the Arm, the engine and DDR share each token's work:

![HAL, driver and synchronization: at load, start, run and complete for the Arm HAL, the v4 engine and shared DDR](figures/hal_schedule.png)

| Component | Function | Tested by |
| --- | --- | --- |
| Engine-mode switch in `llama_context` | Sends each token of a model with the engine's shapes to the HAL, else the CPU graph | HAL host tests; server start with other models |
| HAL token path | Model image, token job, logit conversion with the greedy pick, prefetch | Host tests with the model backend; validate mode on the board (0 bad tokens) |
| Sequence bookkeeping | Keeps the engine's one KV cache in step with llama-server's slots and sequence edits; refuses anything it cannot know | Host transcript tests; benchmark runs |
| Device backend | Registers, polling, timeout, error handling | Host mocks and fault injection; graded runs |
| Golden model | Reference arithmetic for every test (GEMV and the whole engine) | Against reference tensors from the CPU, bit exact with the hardware |

---

## 6. Tasks and tools

### 6.1 Software tasks

| Task | Status |
| --- | --- |
| CPU-only baselines in both modes | Done |
| Measurement tooling: mode scripts, run logger, per-op timers | Done |
| Profile this llama.cpp revision | Done |
| HAL skeleton, hook, software backend, fallback | Done |
| Device backend: driver, registers, polling, timeout | Done |
| HAL on the board in validate mode | Done |
| Per-job overhead and re-profiling | Done |
| Q4_0 format, golden model and HAL support | Done |
| Cacheable result read-back | Done |
| One HAL for every design, the engine's token job | Done |
| CPU cost per token around the engine: early start, prefetch, fused greedy pick | Done |
| Custom models: our own small models in Q4_0 and Q8_0 | Done |
| Robustness suite | Dropped; R-F2's checks cover it in part |

### 6.2 Hardware tasks

| Task | Status |
| --- | --- |
| Interface spec | Done |
| Golden models (GEMV and the whole engine) and test vectors from real model tensors | Done |
| DDR read bandwidth test | Done |
| Kernel driver | Done |
| GEMV core at the DDR ceiling (250 MHz on a direct HP port) | Done |
| Fixed-point Q4_0 x A16 GEMV core and the whole-model engine | Done |
| v4 engine: weight reader on a second master, A8 KV cache, 1,024-beat weight FIFO | Done |
| ASIC synthesis flow | Done |
| Power estimate | Done |
| Area estimate and MRD compliance table | Done |

Platform tasks, all done: repository layout and submission checks, autograder submissions, tutorial
bring-up, Vivado Tcl flow, bitstream load scripts, performance model, design gates, the final submission
check, and this document with the build and run documentation.

### 6.3 Tools

| Tool | Version | Use |
| --- | --- | --- |
| Vitis HLS | 2022.2 | Accelerator C++ to RTL, C simulation, co-simulation, IP export |
| Vivado | 2022.2 | Block design, implementation, bitstream and hwh, timing and utilization reports |
| AArch64 cross-compiler | Xilinx 2022.2 | Board builds of `llama-server`, the tests and the driver |
| Cadence Genus | 21.18 with NanGate45 (FreePDK45) | ASIC area, timing and power |
| CACTI | the HewlettPackard/cacti repository, a submodule in `soc/asic/` | ASIC memory area and energy |
| PYNQ | 3.0.1 on the board | Run-time bitstream loading, as the grader does |
| Course benchmark harness | Lab 1 | Speed and score |
| Python 3, `gguf-py` | 3.11 on the hosts | Test vectors, performance model, lint |
| GitHub, Classroom 50 | n/a | Reviews, lint check, submission |

---

## 7. Constraints

| Constraint | Value | Consequence |
| --- | --- | --- |
| DDR | 2 GB total, about 1.64 GB available after boot, no swap [M] | Not binding for the final models (2 to 4 MB) |
| Contiguous memory | CMA 1 GB on our board and the grader's; it fragments with uptime [M] | The model image (a few MB), the KV cache (3.6 MB) and the logits are small driver buffers, each physically contiguous |
| FPGA resources (ZU3EG) | 70,560 LUT, 141,120 FF, 360 DSP, 216 BRAM tiles [M] | The final design uses 79% of the LUTs; the A8 KV cache's attention had to be narrowed to fit [M] |
| Memory bandwidth | The PL reads at most 3.84 GB/s from DDR; one HP port delivers 16 bytes per PL cycle up to that [M] | Speed is bound by weight bandwidth; the PL clock, fewer bytes per weight and a separate weight port are the levers |
| Grader | One core at 300 MHz (`-t 1 -tb 1`); builds `llama-server` from our source; runs as root; loads the bitstream, our module and overlay; model from a public URL with a hash; 1-hour run limit; scores published once a day [M, course answers and graded runs] | No setup script (R-S9); model hosted publicly with a pinned URL (R-S3) |
| Numerics | Exact fixed point: A16 activations, A8 KV cache, 24-bit norm weights, logits as X32 | Bit exact against the golden model; tokens can differ from the CPU's, and the score is the check (R-F3, R-F4) |
| Model shapes | Compiled into the engine: width 288, FFN 768, 6 heads, context 512, vocabulary up to 4,096, up to 6 layers | Models are trained for these shapes; another shape needs a new bitstream |
| ASIC area | 0.5 mm² at 28 nm; the final design is 0.480 mm² | The weight FIFO is 1,024 beats: a 4,096-beat FIFO was 0.589 mm², for about 1% more speed [M] |
| ASIC flow | Genus with NanGate45 at 45 nm, CACTI for memories; 28 nm by stated scaling | Area and power at 28 nm are estimates [E] |
| Shared board | One Ultra96 for three people | Announce board use; own directories; host-side tests for everything that does not need hardware |
| Tools | 2022.2 releases on the LRC servers; CI runs lint, a host build of `llama-server` (the grader's target, default options) and the HAL test; board tests run by hand | Builds and tests run on the LRC machines and the board |
| Schedule | Code and presentation due Dec 10 | Designs frozen on Dec 7 |

---

## 8. Development plan

### 8.1 Resources and cross-functional roles

| Who | Track | Owns |
| --- | --- | --- |
| vinle0 | Software | CPU baselines and profiling, the HAL and its integration into llama.cpp and `llama-server`, validate mode, the per-token CPU cost around the engine, host tests |
| Capheuss | Hardware | Interface spec, golden models, the GEMV cores and the whole-model engine in HLS, Vivado flow and bitstreams, kernel driver, board bring-up and on-board tests, ASIC area and power estimates, repository and submission |
| AayushMerchant | Model development | Model evaluation and choice, our own models trained for the engine's shapes (quantization-aware, Q4_0), hosting them on Hugging Face |

Hardware: one Ultra96 board (shared), LRC servers for tools.

### 8.2 Phases

| Phase | Content | Exit | Status |
| --- | --- | --- | --- |
| Concept and study | Lab 1 to 3 results, model choice, profiling | PLAN.md | Done |
| Specification | PRD, interface spec, golden model | This document; INTERFACE.md and the golden model | Done |
| Hardware design | GEMV core in HLS, then bitstream | C simulation and co-simulation pass; timing closed | Done |
| Code development | HAL, driver, device backend | Host tests pass with the model backend | Done |
| Integration and verification | On-board tests, validate mode, benchmark | Gate G1: accelerated benchmark run completes | Done 2026-11-17 |
| Optimization | Bandwidth, read-back, model and quantization, the whole model in the PL, the per-token CPU cost | Gates G2 (Nov 23) and G3 (Nov 29) | Done |
| Freeze and measurement | Final verification ladder, final metrics, ASIC estimates | Frozen Dec 7, submission Dec 10 | Done 2026-12-07 |

### 8.3 Critical success factors

1. **Always a valid submission.** Each graded run is one reviewed change from the last one that scored;
   every accelerated graded run passed [M].
2. **Bandwidth, not arithmetic, decides speed.** The PL reads 3.84 GB/s at most [M]. The gains came from
   fewer bytes per weight (Q4_0), a weight stream of its own, and less CPU time around each token.
3. **The grader's environment.** One core at 300 MHz, CMA fragmentation, a module that must unload
   cleanly. Every graded run reported a clean unload [M].
4. **Numerical agreement.** Bit exactness with the golden model and the score comparison keep accuracy (R-F3, R-F4).
5. **ASIC estimates on the submitted design.** Done; the area margin is small (4%), which capped the
   weight FIFO at 1,024 beats.
6. **One shared board.** Host-side tests for everything that does not need hardware.

---

## Appendix: checklist against the PRD overview (`prd_overview.pdf`)

| Item the overview asks for | Where |
| --- | --- |
| What must be done to complete the project | Sections 1 and 3 |
| All requirements clearly defined | Section 3 |
| High-level features | Sections 2.1 and 3.4 |
| Prioritized list of requirements and features, with a delivery time frame | Section 3 (priority, due milestone and its date) |
| Detailed enough to judge feasibility; what, not how | Sections 3 and 4; the how is in PLAN.md |
| Target release date and its feasibility | Section 2.4 |
| Low-priority requirements kept, with reasons | Section 3.6 |
| Scope of the solution | Section 1.1 |
| Product perspective | Section 2.2 |
| Build versus buy | Section 2.3 |
| Performance requirements, quantified | Section 4 |
| Specific components, each testable | Sections 5.1 and 5.2 (component tables) |
| Requirements: justified, essential / desirable / optional; platforms, inputs, outputs, processing, quality | Section 3 |
| Constraints, general and hardware-specific, with reasons | Section 7 |
| Cross-functional requirements: each group's role, processes, tools | Sections 6 and 8.1 |

Every MRD metric (section 2 of the specification) is R-M1 to R-M5, and every submission rule (sections
0 and 5, plus the course's later answers) is R-S1 to R-S11.
