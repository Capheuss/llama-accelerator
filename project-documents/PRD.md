# Product Requirements Document: Edge-LLM SoC

ECE382M.20 Fall 2026, Team 2. Issue #14. First draft 2026-11-11; this revision 2026-11-17, after the first
design iteration (M1) and the first accelerated graded run. Updated with measured numbers at each gate
(PLAN section 10.1); the final version is #39.

This document says **what** the product must do and **why**. [PLAN.md](PLAN.md) says how we build it,
and [INTERFACE.md](../soc/docs/INTERFACE.md) fixes the hardware/software contract. Every number carries
a tag:

- **[T]** target: what we commit to reach.
- **[E]** estimate: an inference or calculation, to be replaced by a measurement.
- **[M]** measured by us, with the source given.

---

## 1. Overview

### 1.1 Scope

The product is a low-power system-on-chip that runs a small large-language model (LLM) at the edge:
it answers chat prompts on the device, without a server. It consists of one Arm Cortex-A53 core, a
custom hardware accelerator for the LLM's dominant computation, and the modified llama.cpp software that
uses it. The market requirements (MRD, section 3.1) target an ASIC in 45 nm or 32/28 nm. We prototype it
on the Ultra96 board (Zynq UltraScale+ ZU3EG: four A53 cores plus FPGA fabric).

The problem it solves: an LLM on a small CPU is too slow. On the MRD's processor, one A53 at 300 MHz,
llama.cpp alone decodes **0.4 tok/s** [M, `soc/docs/HAL_ACCEPTANCE.md`, Qwen2.5-0.5B Q8_0], below the
MRD's 0.5, and the course benchmark does not finish within its 1-hour limit (22 of 50 items [M, graded
run of 2026-11-13]). About 89% of the CPU time goes into one operation, the Q8_0 dot product inside
matrix-vector products [M, Lab 1 gprof, one thread at 300 MHz]. The product moves that operation into
hardware and keeps everything else on the ARM.

In scope:
- the accelerator (HLS to RTL to FPGA bitstream), its interface to the ARM, a small kernel driver that
  owns its memory, and its driver code (the HAL) inside llama.cpp
- one chosen model file, served by llama.cpp's `llama-server` and scored by the course benchmark
- verification at every level, from the C golden model to on-board runs
- performance, power, area and timing estimates for the ASIC

Out of scope:
- a custom chip layout, board design or operating system
- model training
- changes to the benchmark or the grader

Known limitations the design accepts:
- **Root and our driver are needed.** The accelerator path needs `soc_accel.ko` loaded (the grader loads
  it with the bitstream) and root. Without either, the product still runs, on the CPU only.
- **The board is not the ASIC.** The board's DDR, clocks and FPGA fabric differ from the ASIC. Claims of
  MRD compliance are made in MRD mode on the board (one core at 300 MHz), which is also how the grader
  runs, and backed by a performance model and ASIC synthesis.
- **Accuracy differs slightly.** Results differ from the CPU in the last bits (a different summation
  order). The accuracy requirement allows this within a stated tolerance (R-F3).

### 1.2 Acronyms and definitions

| Term | Meaning |
| --- | --- |
| A53 | Arm Cortex-A53, the CPU core in the MRD and on the board |
| ASIC | Application-specific integrated circuit: the costed product |
| AXI, AXI-Lite | Arm on-chip bus protocols. AXI-Lite for registers, AXI for bulk data |
| CMA | Contiguous memory allocator: a Linux pool of physically contiguous memory, 1 GB on our board and the grader's |
| DDR | Main memory, 2 GB on the board |
| GEMV | General matrix-vector product: one weight matrix times one (or a few) activation vectors |
| GGUF | llama.cpp's model file format |
| HAL | Hardware abstraction layer: the code in llama.cpp that drives the accelerator |
| HLS | High-level synthesis: C++ to RTL (Vitis HLS 2022.2) |
| HP port | A high-performance AXI port through which the FPGA fabric reads DDR (128 bits wide) |
| MRD | Market requirements document: the four cost metrics in the course specification |
| MRD mode | The board run as the MRD processor: one core online at 300 MHz. **The grader runs this way** (`-t 1 -tb 1`, one core at 300 MHz [M, 2026-11-12]) |
| Full speed | Four cores at 1.2 GHz: Lab 1's setting, used for fast iteration only |
| PL / PS | Programmable logic (FPGA fabric) / processing system (the ARM side) |
| Q8_0 | llama.cpp format: blocks of 32 signed 8-bit weights with one 16-bit float scale |
| Q4_0 | The same with 4-bit weights |
| tok/s | Tokens per second; the grader reports one throughput figure per run |
| Score | The course benchmark's accuracy score out of 100 (HellaSwag, ARC-Easy, IFEval items) |
| Pareto front | The leaderboard: submissions not beaten on both speed and score by another |

---

## 2. Product concept and perspective

### 2.1 Concept

A chat-capable instruct model runs in `llama-server`. At model load, the HAL copies every eligible
weight matrix once into contiguous memory that our driver allocates, in a layout the accelerator
streams. For each matrix-vector product, the HAL starts one accelerator job for the whole matrix (up to
8 activation vectors at once during prompt processing), polls until it finishes and hands the results
back to llama.cpp. If anything is missing or fails, the same operation runs on the CPU, and the answer
is the same within tolerance.

### 2.2 Product perspective

| Compared with | Relation |
| --- | --- |
| Stock llama.cpp on one A53 at 300 MHz | The baseline and the fallback. Same model, same answers within tolerance. Decodes 0.4 tok/s and prompts at 0.6 tok/s [M], so it misses the MRD and the grader's time limit |
| Stock llama.cpp at full speed (four cores, NEON, 1.2 GHz) | 5.40 tok/s, score 51.4 [M, Lab 1]. Not the graded configuration. Our accelerator there: prompt 2.3x faster, decode 0.69x [M, HAL_ACCEPTANCE.md], because four NEON cores already read DDR at 3.4 GB/s [M, #16] |
| Labs 2 and 3 (our earlier accelerator) | Same arithmetic, but one dot product per call, weights copied by the CPU, about 36 cycles per block [M, Lab 2 V3]. This product moves the boundary to a whole GEMV per job and has the hardware read weights itself |
| Other teams' submissions | The leaderboard is a Pareto front of speed against score, with free model choice. A point is useful only if no other submission beats it on both axes |

### 2.3 Build versus buy

| Component | Decision | Reason |
| --- | --- | --- |
| LLM runtime | Buy: llama.cpp (this repository) | Required by the course; mature and fast on ARM |
| Model | Buy: public GGUF (Qwen2.5-0.5B-Instruct, LFM2.5-350M); our own quantization mix is an option (R-O8) | The grader downloads it by URL; training is out of scope |
| CPU, DDR controller, AXI interconnect | Buy: Zynq PS on the board, Arm IP in the ASIC | Standard; the MRD fixes the CPU |
| Floating-point units | Buy: Xilinx cores in the FPGA; ChipWare (or DesignWare) components for the ASIC estimate | Standard IP; the substitution is stated (PLAN section 9.3, #27) |
| GEMV accelerator | **Build** (HLS) | No off-the-shelf IP streams Q8_0 records against our interface |
| HAL in llama.cpp | **Build** | Glue between ggml and our hardware; fallback and validation |
| Kernel driver `soc_accel.ko` | **Build** (small) | Contiguous DMA buffers from CMA and the register window; the grader loads it with the bitstream |
| Verification models, performance and power model | **Build** | Needed for the MRD claims |

### 2.4 Release date and feasibility

Release: the final Classroom 50 submission on **2026-12-08** [fixed by the course], with the
presentation on 2026-12-10. It is feasible because the riskiest parts are already done and measured:
- **The product works end to end on the grader.** The first accelerated graded run (2026-11-17,
  `5fedcf69`, Qwen2.5-0.5B) finished all 50 items in 13.1 minutes with score **52.4 at 2.71 tok/s** [M,
  `results/group-2/5fedcf6998a7.json`]. The second (`fb7ded0c`, LFM2.5-350M on the same v1 build) scored
  **51.1 at 4.59 tok/s** in 7.6 minutes [M, `results/group-2/fb7ded0c1335.json`]. The CPU-only
  submission had timed out after 22 items.
- **The MRD speed is met with margin.** 2.9 tok/s decode in MRD mode against 0.5 required [M].
- **The interface, golden model, accelerator v1, bitstream, driver and HAL are merged and tested on the
  board** (#9, #10, #12, #17, #18, #19, #20, #64).
- **What is left is optimization and estimation**, each with a fallback: v2 at 250 MHz is built,
  board-tested and merged (#78); the ASIC flow runs on the v1 RTL (#27); the schedule has a freeze on Dec 7.

---

## 3. Requirements

Classes: **E** essential (the product fails without it), **D** desirable (it makes the product
competitive), **O** optional (considered and kept, with the reason for its low priority). Priority:
**1** must be done first, **2** next, **3** only if time allows. **Due** is the milestone it must be
met by (section 8.3). **Status** is as of 2026-11-17.

### 3.1 MRD metrics (course specification section 2)

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-M1 | Decode speed >= 0.5 tok/s on one A53 at 300 MHz plus accelerators | E | 1 | M1 | MRD performance metric | Board in MRD mode, accelerated build; performance model maps it to the ASIC clock | **Met:** 2.9 tok/s decode [M, HAL_ACCEPTANCE.md]; graded 2.71 (iteration 1) and 4.59 tok/s (iteration 2) [M] |
| R-M2 | Benchmark accuracy score > 20.0 | E | 1 | M1 | MRD performance metric | Course benchmark on the accelerated build | **Met:** 52.4 and 51.1 graded [M] |
| R-M3 | Accelerator area <= 0.5 mm^2 in 45 nm or 32/28 nm | E | 1 | M2 first, M5 final | MRD area metric | ASIC synthesis with FreePDK45 plus a memory estimate; 28 nm by scaling (#27, #34) | Flow running on the v1 RTL (#27) |
| R-M4 | Additional system power for the accelerators < 100 mW | E | 1 | M3 first, M5 final | MRD power metric | Synthesis power report with activity from a real GEMV job, plus memory power (#33) | Not started; waits on #27 |
| R-M5 | The costed SoC is one A53 at 300 MHz plus accelerators, in 45 nm or 32/28 nm; the submitted RTL is the costed RTL | E | 1 | M5 | MRD platform | Every MRD claim states the configuration and the RTL's commit | Ongoing |

### 3.2 Submission rules (course specification sections 0 and 5, and course answers)

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-S1 | Submitted through Classroom 50 before 2026-12-08 | E | 1 | M5 | Deadline | `Submit` workflow run, commit on Classroom 50 `main` (#38) | Pipeline proven; three submissions so far |
| R-S2 | Submitted as a modified llama.cpp repository with all modified code, HLS/RTL files, Vivado files, the bitstream (`.bit`) and the hardware handoff (`.hwh`) | E | 1 | M5 | Grading and reproducibility | Clean-clone build; `scripts/check_submission.py` | Met for every submission so far |
| R-S3 | A top-level `submission.json` that matches the course schema and names the model (`.gguf` URL pinned to a commit, with its SHA-256) and the bitstream and hwh | E | 1 | M0 | The autograder reads it | Schema and hash checks in `scripts/check_submission.py`; `--model` downloads and hashes | Met. #85 briefly put `/resolve/main/` on `dev`; #88 pinned it to `657e078c` before #90, so every graded commit, `fb7ded0c` included, has a pinned URL |
| R-S4 | All benchmarks complete in one run within **1 hour** (raised from the spec's 30 minutes on 2026-11-12), not counting download and build | E | 1 | M1 | Otherwise no score at all | Timed run on the board in MRD mode; the graded run's wall time | **Met:** 13.1 min (iteration 1), 7.6 min (iteration 2) [M, graded] |
| R-S5 | The graded design is on `main` of the Classroom 50 repository; other branches are not graded | E | 1 | M5 | Autograder rule | Score on the daily table | Met |
| R-S6 | Final presentation slides and the code submitted; slides on Canvas | E | 1 | M6 | Course deliverable | M6 checklist (#40) | Not started |
| R-S7 | Individual report rating team members' contributions, on Canvas | E | 1 | M6 | Course deliverable | Each member, by Dec 10 | Not started |
| R-S8 | Design reviews and final presentation in class | E | 1 | M6 | Course activity | Calendar | Ongoing |
| R-S9 | No setup script: the grader loads the bitstream and, if `submission.json` names them, inserts one kernel module and applies one device tree overlay (allowed since 2026-11-13), then runs the benchmark. The module must unload cleanly | E | 1 | M1 | The grader's environment; a leftover module is flagged | Cold start on the board in the grader's order; the graded run reports `module_unloaded_cleanly` | **Met:** unloaded cleanly [M, graded] |
| R-S10 | The product builds from source and serves `llama-server` (not only `llama-cli`) | E | 1 | M1 | The grader builds from our source and the harness launches `llama-server` | Benchmark harness on the board; the graded run | Met |
| R-S11 | The server is ready within the harness's 300 s boot limit, including model load and weight repacking | E | 1 | M1 | Harness timeout | Server-ready time in the benchmark log | **Met:** 59.4 s (iteration 1) and 34.7 s (iteration 2) on the grader [M] |

The public harness also times each item out at 60 s. The grader does not enforce that limit (graded
items up to 226 s still scored [M, FINAL_PROJECT_CONTEXT.md]), so it is a target (section 4), not a
requirement.

### 3.3 Project activities (course specification section 1)

The specification lists the activities the project must include. Each is a deliverable requirement here.

| ID | Activity | Class | Pri | Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| R-A1 | Develop a PRD for the HW/SW implementation | E | 1 | This document (#14, final version #39) | This revision |
| R-A2 | Profile LLMs and choose one suitable for basic tasks at the edge | E | 1 | Lab 1, #3, #26, `soc/model/models.md` | Qwen2.5-0.5B graded; LFM2.5-350M submitted |
| R-A3 | Profile the software to find bottlenecks and optimize it | E | 1 | #3, #25 | Profiled; per-job overhead open (#25) |
| R-A4 | Partition the software into ARM and accelerator components | E | 1 | PLAN section 5, INTERFACE.md | Done |
| R-A5 | Verify that the code keeps its target specification | E | 1 | Verification ladder, PLAN section 8 | Done for v1; repeated per change |
| R-A6 | Synthesize the accelerator to RTL | E | 1 | #12 (HLS, co-simulation) | Done (v1, and v2 in #78) |
| R-A7 | Prototype the accelerator on the FPGA | E | 1 | #17, #18 | Done: v1 at 150 MHz, 618 jobs bit-exact on the board |
| R-A8 | Establish communication between software and hardware | E | 1 | INTERFACE.md, #19, #64 | Done |
| R-A9 | Co-verify the HW/SW prototype | E | 1 | #20 (validate mode), #21 | Done: zero rows out of tolerance over 40.5 M rows [M] |
| R-A10 | High-level performance and power model of the SoC | E | 1 | #22, #33 | In progress |
| R-A11 | Estimate timing, area and power; validate the MRD metrics | E | 1 | #27, #33, #34, #37 | In progress (#27) |
| R-A12 | Integrate, optimize and prototype on the ARM+FPGA board; interface the accelerator to the ARM and optimize the communication | E | 1 | #21, #24, #25, #75, #77 | v1 integrated; v2 and cacheable read-back in progress |

### 3.4 Functional and quality requirements

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-F1 | Every Q8_0 weight matrix-vector product of the chosen model runs on the accelerator when it is available | E | 1 | M1 | 89% of CPU time is there [M, Lab 1]; R-M1 needs it offloaded | Per-tensor counters; acceptance test that every Q8_0 matrix reaches the hook (#13, #20) | **Met:** 169 of 169 tensors packed, none skipped [M] |
| R-F2 | Any missing or failing accelerator part falls back to the CPU with the same results; nothing hangs or aborts in normal mode | E | 1 | M1 | The grader runs unattended; a crash scores 0 | Robustness tests: no driver, no bitstream, double start, killed mid-job, timeout (#35) | Missing driver tested on the server [M]; the rest in #35 |
| R-F3 | Accelerator results agree with the CPU within `2 x (nb + 6) x 2^-24 x S` per row (INTERFACE.md section 8), and bit-exact with the golden model | E | 1 | M1 | Accuracy (R-M2) must not change | `SOC_ACCEL=validate` on the board; on-board standalone test (#18) | **Met** [M, #18, #20] |
| R-F4 | Score with the accelerator within run-to-run noise (about 3 points [E]) of the CPU-only build of the same commit | E | 1 | M2 | The accelerator must not cost accuracy | Benchmark both builds, same commit and seed | 52.4 accelerated against 51.4 CPU-only (Lab 1, four cores) [M]; same-commit pair not run |
| R-F5 | Runs as root with `soc_accel.ko` loaded; without them it runs CPU-only and says why once | E | 1 | M1 | DMA buffers and registers come from the driver | Server start without the driver (#19) | Met [M] |
| R-F6 | Runtime control by environment variable: `SOC_ACCEL=off|on|validate`, `SOC_ACCEL_STRICT=1` for tests; counters printed at exit | E | 2 | M1 | The harness starts `llama-server` itself, so no new command-line flags | HAL tests (#13, #19) | Met |
| R-F7 | The CPU-only build (`GGML_SOC_ACCEL=OFF`) is stock llama.cpp | E | 2 | M0 | Clean baseline from the same commit | Build and benchmark (#1) | Met |
| R-F8 | Tools run from scripts, so anyone can rebuild everything from a clean clone; each committed bitstream records the commit it was built from | E | 2 | M1 | Reproducibility; three people, one board | `soc/vivado/build.sh` writes `<name>.build.txt`; clean-clone rebuild | Met |
| R-F9 | Peak memory fits the board: model, arena and server within the available DDR, with headroom for the OS | E | 1 | M1 | 2 GB DDR, no swap; out of memory kills the run | Peak RSS from the harness (section 4) | **Met:** 966 to 970 MiB peak RSS, Qwen2.5-0.5B [M] |

### 3.5 Competitive requirements

| ID | Requirement | Class | Pri | Due | Justification | Verification | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R-D1 | Submit a point on the Pareto front of speed against score, in the grader's configuration | D | 1 | M5 | That is how the leaderboard ranks; the grader runs one core at 300 MHz | Daily published scores | **Met.** Iteration 5, 32.4 at 61.36 tok/s (`5fc07754`: v2, #77, our fine-tuned tiny-lm-8M), is on the published front, the fastest passing run by 7.0x. It replaced iteration 3's 26.2 at 40.08 (`7e073770`), which it beats on both axes [M, published results, 2026-11-18]. Iterations 1 (52.4 at 2.71), 2 (51.1 at 4.59) and 4 (51.1 at 6.89, LFM2.5 on v2) are beaten on both axes by group-5's 57.1 at 8.51. The next aim is a higher-score point at speed (#29, #81) |
| R-D2 | Weight read bandwidth at the DDR ceiling: higher PL clock, a direct HP port, coalesced result writes | D | 1 | M3 | Speed is bound by weight bandwidth; the PL can read 3.84 GB/s [M, #16] | DDR reader test (#16); on-board job timing (#18, #75) | v1 2.35 GB/s [M]; v2 3.81 GB/s [M, #78] |
| R-D3 | Result read-back and per-job overhead small against job time | D | 1 | M3 | Reading results from the uncached buffer runs at about 58 MB/s: 25.5% of the GEMV time for model M's output matrix at one vector on v2 [M, #75], about 13% of a Qwen token's weight streaming on v1 [E, #22] | rescopy test (`soc/tests/rescopy/`); per-op timers (#25) | Cacheable read-back in #77 |
| R-D4 | At full speed (four cores), beat the CPU on decode at equal score | D | 3 | n/a | Lab 1's setting; not graded | Benchmark, accelerated against CPU-only, full speed | Decode 0.69x of the CPU [M]; low priority since the grader runs one core |

### 3.6 Optional requirements, with the reason for their low priority

| ID | Requirement | Class | Pri | Why it is low priority |
| --- | --- | --- | --- | --- |
| R-O1 | Q4_0 weights (format, HAL and a v3 core) | O | 2 | Up to about 1.9x the bandwidth-limited speed [E], but accuracy must be measured and it needs a new core. Decided at gate G2 from data (#29; #30 format and HAL, #81 core) |
| R-O2 | Accelerate other operations (activation quantization, attention, norms, whole layers) | O | 3 | With the GEMVs offloaded, the rest is spread thin (no other operation above 1.4% [M, Lab 1]). Taken only if a profile of the accelerated system shows one above 5% (#79) |
| R-O3 | More than 8 activation vectors per job (longer prefill batches) | O | 3 | At 8 vectors a job already costs only 2 to 6% more than one [M, #18]; more needs more on-chip memory (area, R-M3) |
| R-O4 | A larger model (for example Qwen2.5-1.5B at 4 bits) for a high-score point | O | 3 | Needs speed headroom and fits 2 GB only at 4 bits [E]; also raises `SOC_ACCEL_MAX_COLS` (INTERFACE.md section 5) |
| R-O5 | Interrupt-driven completion | O | 3 | The driver could now take an interrupt, but polling costs nothing on a single-threaded server waiting for the result, and each interrupt adds a system call per job |
| R-O6 | Extend the Lab 3 virtual platform to the new accelerator | O | 3 | Co-simulation, the model backend and the board already cover RTL and HAL (#13 keeps a stand-in) |
| R-O7 | A hybrid split of rows between CPU threads and the accelerator | O | 3 | The grader gives one core, which is busy driving the accelerator |
| R-O8 | Our own GGUF (own quantization mix, hosted publicly) | O | 3 | Allowed by the schema, but one more artifact to build, host and hash; only if G2 shows a better Pareto point |
| R-O9 | Hardware cycle counter in the accelerator | O | 3 | Software times jobs with the ARM's generic timer; the DDR reader IP (#16) measured the bus directly |
| R-O10 | Address translation in hardware (chunk table, `XLATE`) | O | 3 | The driver's CMA buffers are physically contiguous and matrices are split at whole rows, so jobs never span a gap [M, #19] |

---

## 4. Performance requirements

| Quantity | Requirement | Current | Source |
| --- | --- | --- | --- |
| Decode speed, MRD mode (one A53 at 300 MHz + accelerator) | >= 0.5 tok/s [T, R-M1] | CPU only 0.4; accelerated **2.9** tok/s (7.25x) [M] | `llama-cli`, Qwen2.5-0.5B Q8_0, HAL_ACCEPTANCE.md |
| Prompt speed, MRD mode | As high as possible: most of the benchmark is prompt processing | CPU only 0.6; accelerated **11.7** tok/s (19.5x) [M] | Same |
| Graded throughput | Highest on the Pareto front at the chosen score [T, R-D1] | **2.71 tok/s at 52.4** (iteration 1); **4.59 tok/s at 51.1** (iteration 2); **40.08 tok/s at 26.2** (iteration 3, on the front); **6.89 tok/s at 51.1** (iteration 4: iteration 2's model on v2 and #77, 1.50x); **61.36 tok/s at 32.4** (iteration 5, fine-tuned tiny-lm-8M, on the front) [M] | Graded runs `5fedcf69`, `fb7ded0c` (2026-11-17), `7e073770`, `8e0e2115` and `5fc07754` (2026-11-18) |
| Accuracy score | > 20.0 [T, R-M2]; within noise of CPU-only [T, R-F4] | 52.4 (iteration 1), 51.1 (iteration 2), 26.2 (iteration 3), 51.1 (iteration 4), 32.4 (iteration 5) [M] | Graded runs |
| Benchmark run time | <= 1 hour whole run [T, R-S4]; <= 60 s per item [T, harness target] | 13.1 min, items 3.9 to 82.8 s, median about 9 s (iteration 1); 7.6 min (iteration 2); 2.0 min (iteration 3); 5.5 min (iteration 4); 73 s (iteration 5) [M] | Graded run logs |
| Server start-up | <= 300 s including model load and repacking [T, R-S11] | 59.4 s (iteration 1), 34.7 s (iteration 2), 1.7 s (iteration 3), 37.4 s (iteration 4) and 1.7 s (iteration 5) on the grader; 28 to 30 s accelerated on our board, 22 s CPU fallback [M] | Graded runs; #80; HAL_ACCEPTANCE.md |
| Peak memory (R-F9) | <= 1.5 GB resident [T] | 966 to 970 MiB with a 512 MiB weight arena [M] | HAL_ACCEPTANCE.md |
| Weight read rate | At the DDR ceiling, 3.84 GB/s [T, R-D2] | v1 at 150 MHz: 2.35 to 2.39 GB/s; v2 at 250 MHz: 3.79 to 3.82 GB/s [M] | #18 board test; #78 |
| Result read-back | Not more than 10% of GEMV time [T, R-D3] | About 58 MB/s from the uncached buffer: 25.5% of the GEMV time for model M's output matrix on v2 [M]; about 13% per Qwen token on v1 [E, #22] | `soc/model/rescopy.csv` (#75) |
| Accelerator area (45 nm) | <= 0.5 mm^2 [T, R-M3] | Not estimated yet; FPGA v1: 239 DSP, 18,346 LUT, 23,950 FF, 25.5 BRAM tiles [M, post-route] | #17; ASIC estimate in #27, #34 |
| Accelerator power | < 100 mW additional [T, R-M4] | Not estimated | #33 |
| Accelerator clock | Highest that closes timing [T]; ASIC clock from synthesis | FPGA v1 150 MHz (WNS +1.470 ns), v2 250 MHz (WNS +0.190 ns) [M, post-route] | #17, #78 |
| Numerical agreement | Bit-exact with the golden model; CPU within the R-F3 bound | Bit-exact in simulation and on the board (618 jobs); zero of 40.5 M rows out of bound in validate mode [M] | #18, #20 |

Speed numbers are measured on the board in the stated mode, or by the grader; the run log records the
number of cores, the CPU frequency and the PL clock.

---

## 5. Strawman design

Details in PLAN sections 5 and 6 and INTERFACE.md. This section shows the components and how each is
tested.

### 5.1 System block diagram

```
 +------------------------------- Zynq UltraScale+ (ASIC: A53 + accelerator) --------------------+
 |                                                                                                 |
 |  PS                                                     PL (ASIC: accelerator block)            |
 |  +-------------------------+   AXI-Lite (HPM0)   +------------------------------------------+  |
 |  | Cortex-A53 (1 core in   |-------------------->| registers: rows, cols, vecs, addresses,  |  |
 |  | the MRD and on the      |   poll status       | start, return code, version, capabilities|  |
 |  | grader; 4 on the board) |<--------------------|                                          |  |
 |  |  llama-server + HAL     |                     |  activation records (up to 8 vectors)    |  |
 |  +-------------------------+                     |  weight reader -> scale decode ->        |  |
 |              |                                   |  int8 MAC (16 per beat) -> FP accumulate |  |
 |              | DDR controller                    |  -> combine tree -> result writer        |  |
 |  +-------------------------+   AXI (HP0 in v1,   +------------------------------------------+  |
 |  | DDR 2 GB: weight arena  |   HP1 in v2, 128 b)              |                                 |
 |  | (CMA buffers from       |<----- weight reads, activation reads, result writes             |
 |  | soc_accel.ko), I/O buf  |                                                                    |
 |  +-------------------------+                                                                    |
 +-------------------------------------------------------------------------------------------------+
```

| Component | Function | Tested by |
| --- | --- | --- |
| Accelerator (HLS IP `soc_gemv`) | One Q8_0 GEMV per job for up to 8 vectors, reading weights as AXI master | C simulation and co-simulation against the golden model (#12); on-board standalone test (#18) |
| Register file (AXI-Lite) | Job parameters, start, completion, return code, identity and capabilities | Generated-header check (#12); on-board probe and error tests (#18) |
| HP port and DDR path | Weight, activation and result traffic | DDR reader checksum and bandwidth test (#16) |
| Kernel driver `soc_accel.ko` | Contiguous DMA buffers from CMA, the register window, safe release | Driver tests and repeated load and unload on the board (#64) |

### 5.2 Software architecture block diagram

```
 benchmark harness (HTTP)
          |
    llama-server  --  llama.cpp graph  --  ggml-cpu: ggml_compute_forward_mul_mat
                                                |
                                     hook (GGML_SOC_ACCEL)
                                                |
                         +---------- HAL: ggml-cpu/soc-accel/ ----------+
                         |  eligibility, job build (ggml's Q8_0          |
                         |  activations), fallback, counters, validate   |
                         +----------+------------------+-----------------+
                                    |                  |
                       weight arena: repacked     backends: device (/dev/soc_accel:
                       records in driver DMA      registers, polling, timeout) or model
                       buffers, tensor -> pieces  (golden arithmetic in software, host tests)
                                    |
                       soc_accel.ko (CMA buffers, register mmap)
```

| Component | Function | Tested by |
| --- | --- | --- |
| Hook in `mul_mat` | Sends eligible products to the HAL, else the CPU path | Counters per tensor (#13, #20) |
| HAL core | Eligibility, job submission, fallback, validation | Host tests with the model backend (#13); validate mode on the board (#20) |
| Arena | One-time repack of weights into driver buffers, split at whole rows | Repack round trip, host test (#15); board runs (#80) |
| Device backend | Registers, polling, timeout, error handling | Host mocks and fault injection (#19); robustness tests (#35) |
| Golden model | Reference arithmetic for every test | Against Lab 2 and ggml, bit exact (#10) |

---

## 6. Tasks and tools

### 6.1 Software tasks

| Task | Issue | Status |
| --- | --- | --- |
| CPU-only baselines in both modes | #1 | Done |
| Measurement tooling: mode scripts, run logger, per-op timers | #2 | Done |
| Profile this llama.cpp revision | #3 | Done |
| Pinned memory helper (huge pages, kept as a fallback) | #11 | Done |
| HAL skeleton, hook, software backend, fallback | #13 | Done |
| Weight arena and repacking | #15 | Done |
| Device backend: driver, registers, polling, timeout | #19 | Done |
| HAL on the board in validate mode | #20 | Done |
| Per-job overhead and re-profiling | #25 | Open |
| Quantization and model evaluation | #26 | Open |
| Q4_0 format, golden model and HAL (if chosen) | #30 | Open, after G2 |
| Cacheable result read-back | #77 | Open |
| Robustness tests | #35 | Open |

### 6.2 Hardware tasks

| Task | Issue | Status |
| --- | --- | --- |
| Interface spec | #9 | Done |
| Golden model and test vectors | #10 | Done |
| GEMV v1 in HLS | #12 | Done |
| v1 bitstream at 150 MHz | #17 | Done |
| Standalone on-board accelerator test | #18 | Done |
| DDR read bandwidth test | #16 | Done |
| Kernel driver | #64 | Done |
| GEMV v2: 250 MHz on HP1, coalesced result writes | #75, #76 | Done (#78, merged); switching the submission to it is #76 |
| GEMV v3: Q4_0 core (if chosen) | #81 | Open, after G2 |
| ASIC synthesis flow | #27 | In progress |
| Power estimate | #33 | Open |
| Area estimate and MRD compliance table | #34 | Open |

Platform tasks: repository layout and submission checks (#4), autograder pushes (#5, #28, #38), tutorial
bring-up (#6), Vivado Tcl flow (#7), bitstream load scripts (#8), performance model (#22), gates (#21,
#29), final PRD and documentation (#39), slides (#40).

### 6.3 Tools

| Tool | Version | Use |
| --- | --- | --- |
| Vitis HLS | 2022.2 | Accelerator C++ to RTL, C simulation, co-simulation, IP export |
| Vivado | 2022.2 | Block design, implementation, bitstream and hwh, timing and power reports |
| AArch64 cross-compiler | Xilinx 2022.2 | Board builds of tests; llama.cpp builds on the board |
| Cadence Genus | 21.18 with FreePDK45 (OSU `gscl45nm` cells) | ASIC area, timing, power (#27). Synopsys Design Compiler R-2020.09 is installed but does not start on our host (DCSH-1); used if that is fixed |
| PYNQ | 3.0.1 on the board | Run-time bitstream loading, as the grader does |
| Course benchmark harness | Lab 1 | Speed and score |
| Python 3, `gguf-py` | 3.11 on the hosts | Test vectors, performance model, lint |
| GitHub, Classroom 50 | n/a | Reviews, lint check, submission |

---

## 7. Constraints

| Constraint | Value | Consequence |
| --- | --- | --- |
| DDR | 2 GB total, about 1.64 GB available after boot, no swap [M] | Model plus weight arena must fit (R-F9); larger models only at 4 bits (R-O4) |
| Contiguous memory | CMA 1 GB on our board and the grader's; it fragments with uptime, so no single 700 MB block [M, #64] | The weight arena is several buffers, 4 to 256 MiB each, with matrices split at whole rows |
| FPGA resources (ZU3EG) | 70,560 LUT, 141,120 FF, 360 DSP, 216 BRAM tiles [M] | v1 uses 66% of the DSPs [M]; a wider datapath needs fewer bits per weight (Q4_0) rather than more multipliers |
| Memory bandwidth | The PL reads at most 3.84 GB/s from DDR; one HP port delivers 16 bytes per PL cycle up to that [M, #16] | Speed is bound by weight bandwidth; the PL clock and fewer bytes per weight are the levers |
| Grader | One core at 300 MHz (`-t 1 -tb 1`); builds `llama-server` from our source; runs as root; loads the bitstream, our module and overlay; model from a public URL with a hash; 1-hour run limit; scores published once a day [M, course answers and graded runs] | No setup script (R-S9); model hosted publicly with a pinned URL (R-S3) |
| Numerics | IEEE FP32, no fused multiply-add, fixed summation order with `SOC_ACCEL_NACC` accumulators | Bit-exact against the golden model; CPU agreement only within tolerance (R-F3) |
| ASIC flow | Xilinx FP cores cannot be synthesized for an ASIC; the installed 45 nm library is OSU's `gscl45nm`, not Nangate; Design Compiler does not start on our host | ChipWare stand-ins for the FP cores, stated (#27); Genus in place of DC |
| Shared board | One Ultra96 for three people | Announce board use; own directories; host-side tests for everything that does not need hardware |
| Tools | 2022.2 releases on the LRC servers; CI runs lint, a host build of `llama-server` (the grader's target, default options) and the HAL test; board tests run by hand | Builds and tests run on the LRC machines and the board |
| Schedule | Code due Dec 8, presentation Dec 10 | Freeze on Dec 7 (section 8.3) |

---

## 8. Development plan

### 8.1 Resources and cross-functional roles

| Who | Track | Owns |
| --- | --- | --- |
| vinle0 | Software | Baselines, profiling, HAL, arena, validation, robustness, model evaluation |
| AayushMerchant | Hardware | Interface, golden model, GEMV v1 and its bitstream, on-board accelerator test, Q4_0 format, golden model and HAL support (#30), ASIC estimates and power, PRD |
| Capheuss | Platform | Repository and submission, Vivado flow, board bring-up, driver, DDR test, v2, v3 (the Q4_0 core, #81), gates, performance model |

Hardware: one Ultra96 board (shared), LRC servers for tools. Every change goes through a reviewed pull
request into `dev`; a merge from `dev` into `master` is a graded submission (AGENTS.md).

### 8.2 Phases

| Phase | Content | Exit | Status |
| --- | --- | --- | --- |
| Concept and study | Lab 1 to 3 results, model choice, profiling | PLAN.md | Done |
| Specification | PRD, interface spec, golden model | This document; INTERFACE.md and the golden model | Done (PRD in review) |
| Hardware design | GEMV v1 in HLS, then bitstream | C simulation and co-simulation pass; timing closed | Done (v1 at 150 MHz) |
| Code development | HAL, arena, driver, device backend | Host tests pass with the model backend | Done |
| Integration and verification | On-board tests, validate mode, benchmark both modes | Gate G1: accelerated benchmark run completes | **Done** (graded 2026-11-17) |
| Optimization | Bandwidth (v2), result read-back, model and quantization choice | Gate G2 (Nov 23), G3 (Nov 29) | In progress |
| Freeze and measurement | Final verification ladder, final metrics, ASIC estimates | Freeze Dec 7, submission Dec 8 | |

### 8.3 Schedule

| Date | Milestone | Status |
| --- | --- | --- |
| Fri Nov 13 | M0: CPU-only pipeline proven and pushed to the autograder; GEMV v1 passes C simulation | Done |
| **Tue Nov 17** | **M1: first design iteration**: accelerated `llama-server` completes the benchmark; PRD draft | **Done**: 52.4 at 2.71 tok/s graded; iteration 2 (LFM2.5-350M) 51.1 at 4.59 tok/s |
| Mon Nov 23 | M2: gate G2, model and quantization decision; first ASIC synthesis numbers | |
| Sun Nov 29 | M3: gate G3, last feature; performance, power and area model with real numbers | |
| Mon Dec 7 | M4: freeze | |
| **Tue Dec 8** | **M5: final submission** | |
| Thu Dec 10 | M6: presentation, slides, peer reports | |

One change per graded run, so each run's effect is known: iteration 2 changes only the model
(LFM2.5-350M), iteration 3 the hardware (v2) and the result read-back (#77) on a fixed model
(`soc/model/models.md`, #29).

### 8.4 Critical success factors

1. **Always a valid submission.** Each graded run is one reviewed change from the last one that scored.
2. **Bandwidth, not arithmetic, decides speed.** The PL reads 3.84 GB/s at most [M]; v2 reaches 3.81. The
   next gains are fewer bytes per weight (Q4_0) and less CPU time around each job (result read-back,
   per-job overhead).
3. **The grader's environment.** One core at 300 MHz, CMA fragmentation, a module that must unload
   cleanly. Every graded run so far reported a clean unload [M].
4. **Numerical agreement.** Validate mode and score comparison at every change keep accuracy (R-F3, R-F4).
5. **ASIC estimates on time.** Area and power are graded and still open; the synthesis flow on the v1
   RTL is the critical path to R-M3 and R-M4 (#27, then #33, #34).
6. **One shared board.** Host-side tests for everything that does not need hardware, and announced
   board use.

---

## Appendix: checklist against the PRD overview (`prd_overview.pdf`)

| Item the overview asks for | Where |
| --- | --- |
| What must be done to complete the project | Sections 1 and 3 |
| All requirements clearly defined | Section 3 |
| High-level features | Sections 2.1 and 3.4 |
| Prioritized list of requirements and features, with a delivery time frame | Section 3 (priority, due milestone); section 8.3 (dates) |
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
