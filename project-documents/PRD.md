# Product Requirements Document: Edge-LLM SoC

ECE382M.20 Fall 2026, Team 2. Draft for team review, 2026-11-11 (issue #14). Updated with measured
numbers at each gate (PLAN section 10.1).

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
llama.cpp alone is expected to decode only about 0.3 to 0.45 tokens per second [E, PLAN section 1],
below the MRD's 0.5. About 89% of the CPU time goes into one operation, the Q8_0 dot product inside
matrix-vector products [M, Lab 1 gprof, one thread at 300 MHz]. The product moves that operation into
hardware and keeps everything else on the ARM.

In scope:
- the accelerator (HLS to RTL to FPGA bitstream), its interface to the ARM, and its driver code (the HAL)
  inside llama.cpp
- one chosen model file, served by llama.cpp's `llama-server` and scored by the course benchmark
- verification at every level, from the C golden model to on-board runs
- performance, power, area and timing estimates for the ASIC

Out of scope:
- a custom chip layout, board design or operating system
- model training
- changes to the benchmark or the grader

Known limitations the design accepts:
- **Root needed.** The accelerator path needs root on the board: it reaches hardware registers and
  pinned memory from user space. Without root the product still runs, on the CPU only.
- **The board is not the ASIC.** The board's DDR, clocks and four cores differ from the ASIC. Claims of
  MRD compliance are made in MRD mode on the board (one core at 300 MHz) and backed by a performance
  model.
- **Accuracy differs slightly.** Results differ from the CPU in the last bits (a different summation
  order). The accuracy requirement allows this within a stated tolerance (R-F4).

### 1.2 Acronyms and definitions

| Term | Meaning |
| --- | --- |
| A53 | Arm Cortex-A53, the CPU core in the MRD and on the board |
| ASIC | Application-specific integrated circuit: the costed product |
| AXI, AXI-Lite | Arm on-chip bus protocols. AXI-Lite for registers, AXI for bulk data |
| CMA | Contiguous memory allocator: a Linux pool of physically contiguous memory, 128 MB on our board |
| DDR | Main memory, 2 GB on the board |
| GEMV | General matrix-vector product: one weight matrix times one activation vector |
| GGUF | llama.cpp's model file format |
| HAL | Hardware abstraction layer: the code in llama.cpp that drives the accelerator |
| HLS | High-level synthesis: C++ to RTL (Vitis HLS 2022.2) |
| HP port | A high-performance AXI port through which the FPGA fabric reads DDR (128 bits wide) |
| MRD | Market requirements document: the four cost metrics in the course specification |
| MRD mode | The board run as the MRD processor: one core online at 300 MHz |
| Full speed | The board as the grader runs it: four cores at 1.2 GHz |
| PL / PS | Programmable logic (FPGA fabric) / processing system (the ARM side) |
| Q8_0 | llama.cpp format: blocks of 32 signed 8-bit weights with one 16-bit float scale |
| Q4_0 | The same with 4-bit weights |
| tok/s | Decoded tokens per second, `decode_tok_s` in the course benchmark |
| Score | The course benchmark's accuracy score out of 100 (HellaSwag, ARC-Easy, IFEval-style items) |
| Pareto front | The leaderboard: submissions not beaten on both speed and score by another |

---

## 2. Product concept and perspective

### 2.1 Concept

A chat-capable instruct model (start: Qwen2.5-0.5B-Instruct, Q8_0) runs in `llama-server`. At model load,
the HAL copies every eligible weight matrix once into pinned memory, in a layout the accelerator streams.
For each matrix-vector product, the HAL quantizes the activation, starts one accelerator job for the whole
matrix, waits for it to finish and hands the results back to llama.cpp. If anything is missing or fails,
the same operation runs on the CPU, and the answer is the same within tolerance.

### 2.2 Product perspective

| Compared with | Relation |
| --- | --- |
| Stock llama.cpp on the A53 alone | The baseline and the fallback. Same model, same answers within tolerance. On one A53 at 300 MHz it is expected to miss 0.5 tok/s [E]. At full speed (four cores, NEON) it does 5.40 tok/s with score 51.4 [M, Lab 1] |
| Labs 2 and 3 (our earlier accelerator) | Same arithmetic, but one dot product per call, weights copied by the CPU, about 36 cycles per block [M, Lab 2 V3]. This product moves the boundary to a whole GEMV per job and has the hardware read weights itself |
| Other teams' submissions | The leaderboard is a Pareto front of speed against score, with free model choice. Most teams likely start from the same Qwen2.5-0.5B Q8_0 point [E]. A point is useful only if no other submission beats it on both axes |

### 2.3 Build versus buy

| Component | Decision | Reason |
| --- | --- | --- |
| LLM runtime | Buy: llama.cpp (this repository) | Required by the course; mature and fast on ARM |
| Model | Buy: public GGUF (Qwen2.5-0.5B-Instruct); our own quantization mix is an option (R-O8) | The grader downloads it by URL; training is out of scope |
| CPU, DDR controller, AXI interconnect | Buy: Zynq PS on the board, Arm IP in the ASIC | Standard; the MRD fixes the CPU |
| Floating-point units | Buy: Xilinx cores in the FPGA; DesignWare components for the ASIC estimate | Standard IP; the substitution is stated (PLAN section 9.3) |
| GEMV accelerator | **Build** (HLS) | No off-the-shelf IP streams Q8_0 records against our interface |
| HAL in llama.cpp | **Build** | Glue between ggml and our hardware; fallback and validation |
| Pinned memory helper | **Build** | No boot change allowed on the grader's board, so no large CMA (section 7) |
| Verification models, performance and power model | **Build** | Needed for the MRD claims |

### 2.4 Release date and feasibility

Release: the final Classroom 50 submission on **2026-12-08** [fixed by the course], with the
presentation on 2026-12-10. It is feasible because:
- **The baseline already passes.** Stock llama.cpp meets the score requirement (51.4 against 20 [M]),
  so the product never has a non-working fallback.
- **The parts most likely to fail were tested first.**
  - Pinned memory: 800 MB pinned with proven physical addresses [M, #11].
  - Interface spec and golden model: done [M, #9, #10].
  - Accelerator v1: passes C simulation and co-simulation bit exact [M, #12].
- **The schedule has a cut line** (section 8.3): the end-to-end run comes before any optimization.

---

## 3. Requirements

Classes: **E** essential (the product fails without it), **D** desirable (it makes the product
competitive), **O** optional (considered and kept, with the reason for its low priority). Priority:
**1** must be done first, **2** next, **3** only if time allows. Verification names the check that
proves the requirement; "PLAN 8" refers to PLAN section 8, the verification ladder.

### 3.1 MRD metrics (course specification section 2)

| ID | Requirement | Class | Pri | Justification | Verification |
| --- | --- | --- | --- | --- | --- |
| R-M1 | Decode speed >= 0.5 tok/s on one A53 at 300 MHz plus accelerators | E | 1 | MRD performance metric | Benchmark on the board in MRD mode, accelerated build; performance model maps it to the ASIC clock |
| R-M2 | Benchmark accuracy score > 20.0 | E | 1 | MRD performance metric | Course benchmark (Lab 1 harness, seed 42) on the accelerated build |
| R-M3 | Accelerator area <= 0.5 mm^2 in 45 nm or 32/28 nm | E | 1 | MRD area metric | Design Compiler, FreePDK45, plus memory estimate; 28 nm by scaling (#27, #34) |
| R-M4 | Additional system power for the accelerators < 100 mW | E | 1 | MRD power metric | DC `report_power` with activity from a real GEMV job, plus memory power (#33) |
| R-M5 | The costed SoC is one A53 at 300 MHz plus accelerators, in 45 nm or 32/28 nm | E | 1 | MRD platform | Every MRD claim states the configuration; the submitted RTL is the costed RTL |

### 3.2 Submission rules (course specification sections 0 and 5)

| ID | Requirement | Class | Pri | Justification | Verification |
| --- | --- | --- | --- | --- | --- |
| R-S1 | Submitted through Classroom 50 before 2026-12-08 | E | 1 | Deadline | `Submit` workflow run, commit on Classroom 50 `main` (#38) |
| R-S2 | Submitted as a modified llama.cpp repository with all modified code, HLS/RTL files, Vivado files, the bitstream (`.bit`) and the hardware handoff (`.hwh`) | E | 1 | Grading and reproducibility | `scripts/submit.sh --check`; clean-clone build |
| R-S3 | A top-level `submission.json` that matches the course schema and names the model (`.gguf` URL and hash) and the bitstream and hwh | E | 1 | The autograder reads it | Schema check and hash check in `scripts/check_submission.py` |
| R-S4 | All benchmarks complete without timing out: whole run within 30 minutes | E | 1 | Otherwise no autograded score | Timed full benchmark run on the board (#35) |
| R-S5 | The graded design is on the `main` branch of the Classroom 50 repository; other branches are not graded | E | 1 | Autograder rule | Score appears on the daily table |
| R-S6 | Final presentation slides and the code submitted; slides on Canvas | E | 1 | Course deliverable | M6 checklist (#40) |
| R-S7 | Individual report rating team members' contributions, on Canvas | E | 1 | Course deliverable | Each member, by Dec 10 |
| R-S8 | Design reviews and final presentation in class | E | 1 | Course activity | Calendar |
| R-S9 | No setup step on the grader's board beyond loading our bitstream: no kernel module, device tree overlay or boot change | E | 1 | The grader only loads the bitstream and runs the benchmark (PLAN section 13) | Cold-start test: load the bitstream, start `llama-server` with nothing else prepared |
| R-S10 | The product builds and serves `llama-server` (not only `llama-cli`) | E | 1 | The harness launches `llama-server` | Benchmark harness run on the board |
| R-S11 | Each benchmark item finishes within 60 s and the server starts within 300 s | E | 1 | Harness timeouts: an item that times out scores 0 | Per-item times in the benchmark log |

### 3.3 Project activities (course specification section 1)

The specification lists the activities the project must include. Each is a deliverable requirement here.

| ID | Activity | Class | Pri | Evidence |
| --- | --- | --- | --- | --- |
| R-A1 | Develop a PRD for the HW/SW implementation | E | 1 | This document (#14, final version #39) |
| R-A2 | Profile LLMs and choose one suitable for basic tasks at the edge | E | 1 | Lab 1, #3, #26 |
| R-A3 | Profile the software to find bottlenecks and optimize it | E | 1 | #3, #25 |
| R-A4 | Partition the software into ARM and accelerator components | E | 1 | PLAN section 5, INTERFACE.md |
| R-A5 | Verify that the code keeps its target specification | E | 1 | Verification ladder, PLAN section 8 |
| R-A6 | Synthesize the accelerator to RTL | E | 1 | #12 (HLS, co-simulation) |
| R-A7 | Prototype the accelerator on the FPGA | E | 1 | #17, #18 |
| R-A8 | Establish communication between software and hardware | E | 1 | INTERFACE.md, #19 |
| R-A9 | Co-verify the HW/SW prototype | E | 1 | #20 (validate mode), #21 |
| R-A10 | High-level performance and power model of the SoC | E | 1 | #22, #33 |
| R-A11 | Estimate timing, area and power; validate the MRD metrics | E | 1 | #27, #33, #34, #37 |
| R-A12 | Integrate, optimize and prototype on the ARM+FPGA board; interface the accelerator to the ARM and optimize the communication | E | 1 | #21, #23, #24, #25 |

### 3.4 Functional and quality requirements

| ID | Requirement | Class | Pri | Justification | Verification |
| --- | --- | --- | --- | --- | --- |
| R-F1 | Every Q8_0 weight matrix-vector product of the chosen model runs on the accelerator when it is available | E | 1 | 89% of CPU time is there [M, Lab 1]; R-M1 needs it offloaded | Per-tensor counters; acceptance test that every Q8_0 matrix reaches the hook (#13, #20) |
| R-F2 | Any missing or failing accelerator part falls back to the CPU with the same results; nothing hangs or aborts in normal mode | E | 1 | The grader runs unattended; a crash scores 0 | Robustness tests: no bitstream, double start, killed mid-job, timeout (#35) |
| R-F3 | Accelerator results agree with the CPU within `2 x (nb + 6) x 2^-24 x S` per row (INTERFACE.md section 8) | E | 1 | Accuracy (R-M2) must not change | `SOC_ACCEL=validate` on the board: zero rows out of tolerance (#20) |
| R-F4 | Score with the accelerator within run-to-run noise (about 3 points [E]) of the CPU-only build of the same commit | E | 1 | The accelerator must not cost accuracy | Benchmark both builds, same commit and seed |
| R-F5 | Runs as root on the board; without root it runs CPU-only and says why once | E | 1 | `/dev/mem`, huge pages and `pagemap` need root [M, #11] | Diagnostic run without root (#5, #11) |
| R-F6 | Runtime control by environment variable: `SOC_ACCEL=off|on|validate`, strict mode for tests; counters printed at exit | E | 2 | The harness starts `llama-server` itself, so no new command-line flags | HAL tests (#13, #19) |
| R-F7 | The CPU-only build (`GGML_SOC_ACCEL=OFF`) is stock llama.cpp | E | 2 | Clean baseline from the same commit | Build and benchmark (#1) |
| R-F8 | Tools run from scripts, so anyone can rebuild everything from a clean clone | E | 2 | Reproducibility; three people, one board | Clean-clone rebuild of HLS, Vivado and llama.cpp |
| R-F9 | Peak memory fits the board: model, arena and server within the available DDR, with headroom for the OS | E | 1 | 2 GB DDR, no swap; out of memory kills the run | Peak RSS from the harness (section 4) |

### 3.5 Competitive requirements

| ID | Requirement | Class | Pri | Justification | Verification |
| --- | --- | --- | --- | --- | --- |
| R-D1 | At full speed, beat the four-core CPU on decode speed at equal score | D | 1 | The leaderboard compares speed; matching the CPU earns no place | Benchmark, accelerated against CPU-only, full speed |
| R-D2 | Submit a point on the Pareto front of speed against score | D | 2 | That is how the leaderboard ranks | Daily published scores |
| R-D3 | Weight read bandwidth well above one HP port: a second HP port, one block per cycle, a higher PL clock | D | 1 | At full speed the CPU is already near the DDR limit for Q8_0 [E, PLAN section 1] | DDR reader test (#16), co-simulation cycles, on-board tok/s (#23, #24) |
| R-D4 | Per-job overhead small against job time (target below 100 us per job [T]) | D | 2 | About 170 jobs per token: 100 us each is 17 ms per token [E] | Per-op timers (#25) |
| R-D5 | Address translation in hardware (chunk table, interface v2), so one job covers a whole matrix in any pinned memory | D | 2 | Without it, jobs split at physical discontinuities: 1 to 398 pieces seen for 800 MB [M, #11] | Co-simulation and on-board test of `XLATE` |

### 3.6 Optional requirements, with the reason for their low priority

| ID | Requirement | Class | Pri | Why it is low priority |
| --- | --- | --- | --- | --- |
| R-O1 | Q4_0 weights (second kernel variant) | O | 2 | Up to about 1.9x the bandwidth-limited speed [E], but accuracy is not yet measured by us and it needs a second kernel. Decided at gate G2 from data (#26, #30, #31) |
| R-O2 | Accelerate other operations (activation quantization, attention, norms) | O | 3 | With 89% offloaded, the rest is spread thin (no other operation above 1.4% [M, Lab 1]). Taken only if a profile of the accelerated system shows one above 5% |
| R-O3 | Multi-column prefill (several activations per pass over the weights) | O | 3 | Helps only if prefill limits the benchmark; 40 of 50 items are prompt-only, so it is measured first (#3) |
| R-O4 | A larger model (for example Qwen2.5-1.5B at 4 bits) for a high-score point | O | 3 | Needs speed headroom and fits 2 GB only at 4 bits [E]; also raises `SOC_ACCEL_MAX_COLS` (INTERFACE.md section 5) |
| R-O5 | Interrupt-driven completion | O | 3 | Needs a kernel driver or overlay, which R-S9 excludes; polling costs one idle core |
| R-O6 | Extend the Lab 3 virtual platform to the new accelerator | O | 3 | Co-simulation and the software backend already cover RTL and HAL; it would cost a week |
| R-O7 | A hybrid split of rows between CPU threads and the accelerator | O | 3 | Both compete for the same DDR bandwidth; late experiment only |
| R-O8 | Our own GGUF (own quantization mix, hosted publicly) | O | 3 | Allowed by the schema, but one more artifact to build, host and hash; only if G2 shows a better Pareto point |
| R-O9 | Hardware cycle counter in the accelerator | O | 3 | HLS cannot count cycles including bus stalls cleanly; software times jobs with the ARM's generic timer |

---

## 4. Performance requirements

| Quantity | Requirement | Current | Source of current value |
| --- | --- | --- | --- |
| Decode speed, MRD mode (one A53 at 300 MHz + accelerator) | >= 0.5 tok/s [T, R-M1] | CPU only: about 0.3 to 0.45 tok/s [E] | PLAN section 1; measured by #1 |
| Decode speed, full speed (four cores at 1.2 GHz + accelerator) | > 5.40 tok/s at equal score [T, R-D1] | CPU only: 5.40 tok/s, Q8_0 [M] | Lab 1, four cores |
| Accelerator throughput needed for R-M1 | >= 0.3 GMAC/s sustained [E] | v1: one 128-bit beat per cycle, 60 cycles per 896-column row in steady state [M, co-simulation]; about 1.5 GMAC/s at 100 MHz before DDR limits [E] | PLAN section 3.1; #12 |
| Accuracy score | > 20.0 [T, R-M2]; within noise of CPU-only [T, R-F4] | 51.4 CPU-only, Q8_0 [M] | Lab 1 |
| Benchmark run time | <= 30 min whole run; <= 60 s per item; server up within 300 s [T, R-S4, R-S11] | CPU-only runs complete [M] | Lab 1 |
| Start-up cost of the accelerator path | Within the 300 s boot limit together with model load [T]; target below 10 s [T] | Pinning 800 MB: 0.3 to 1.3 s; filling 800 MB by `memcpy`: 0.8 s [M] | #11, quiet board |
| Peak memory (R-F9) | Below the available DDR with OS headroom: target <= 1.5 GB resident [T] | Board: about 1.7 GB available after boot [M]; model 676 MB, arena about 530 MB [E] | #11, PLAN section 4.1 |
| Per-job overhead | < 100 us per job [T, R-D4] | Not measured | #25 |
| Accelerator area (45 nm) | <= 0.5 mm^2 [T, R-M3] | Not estimated yet. v1 FPGA: 15,177 LUT, 14,035 FF, 58 DSP, 20 BRAM_18K [M, HLS estimate] | #12; ASIC estimate in #27, #34 |
| Accelerator power | < 100 mW additional [T, R-M4] | Not estimated | #33 |
| Accelerator clock | Highest that closes timing; FPGA first at 100 MHz [T] | 105.6 MHz [M, HLS estimate, not post-route] | #12; post-route in #17 |
| Numerical agreement | Bit exact with the golden model in simulation; CPU within the R-F3 bound | Bit exact in C simulation and co-simulation; worst CPU difference 0.07 of the bound [M] | #10, #12 |

All speed numbers are measured on the board with the course harness, in the stated mode; the run log
records the number of cores, CPU frequency and PL clock.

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
 |  | Cortex-A53 (1 core in   |-------------------->| registers: rows, cols, addresses, start, |  |
 |  | the MRD; 4 on the board)|   poll status       | return code, version, capabilities       |  |
 |  |  llama-server + HAL     |<--------------------|                                          |  |
 |  +-------------------------+                     |  activation buffer (5.4 KB)              |  |
 |              |                                   |  stream reader -> scale decode ->        |  |
 |              | DDR controller                    |  int8 MAC (16 per beat) -> FP accumulate |  |
 |              |                                   |  -> combine tree -> result writer        |  |
 |  +-------------------------+   AXI (HP0, 128 b)  +------------------------------------------+  |
 |  | DDR 2 GB: pinned arena  |<----- weight reads, activation read, result writes ------+         |
 |  | (huge pages), I/O page  |                                                                    |
 |  +-------------------------+                                                                    |
 +-------------------------------------------------------------------------------------------------+
```

| Component | Function | Tested by |
| --- | --- | --- |
| Accelerator (HLS IP `soc_gemv`) | One Q8_0 GEMV per job, reading weights as AXI master | C simulation and co-simulation against the golden model (#12); on-board standalone test (#18) |
| Register file (AXI-Lite) | Job parameters, start, completion, return code | Generated-header check (#12); on-board protocol test (#18) |
| HP port and DDR path | Weight, activation and result traffic | DDR reader checksum and bandwidth test (#16) |
| Pinned memory | 2 MB huge pages with known physical addresses | On-board read-back proof (#11) |

### 5.2 Software architecture block diagram

```
 benchmark harness (HTTP)
          |
    llama-server  --  llama.cpp graph  --  ggml-cpu: ggml_compute_forward_mul_mat
                                                |
                                     hook (GGML_SOC_ACCEL)
                                                |
                         +---------- HAL: ggml-cpu/soc-accel/ ----------+
                         |  eligibility, activation quantization,        |
                         |  job build, fallback, counters, validate mode |
                         +----------+------------------+-----------------+
                                    |                  |
                       arena: pinned huge pages,   backends: device (/dev/mem registers,
                       repacked weights,           polling, timeout) or model (golden
                       tensor -> offset map        model in software, for host tests)
                                    |
                       pinned memory helper (soc/sw/pinned_mem)
```

| Component | Function | Tested by |
| --- | --- | --- |
| Hook in `mul_mat` | Sends eligible products to the HAL, else the CPU path | Counters per tensor (#13) |
| HAL core | Eligibility, quantization, job submission, fallback, validation | Host tests with the model backend (#13); validate mode on the board (#20) |
| Arena | One-time repack of weights into pinned memory | Repack/unpack round trip, host test (#15) |
| Device backend | Registers, polling, timeout, error handling | Fault-injection tests (#19, #35) |
| Golden model | Reference arithmetic for every test | Against Lab 2 and ggml, bit exact (#10) |

---

## 6. Tasks and tools

### 6.1 Software tasks

| Task | Issue | Track |
| --- | --- | --- |
| CPU-only baselines in both modes | #1 | software |
| Measurement tooling: mode scripts, run logger, per-op timers | #2 | software |
| Profile this llama.cpp revision | #3 | software |
| Pinned memory helper with on-board proof | #11 | software |
| HAL skeleton, hook, software backend, fallback | #13 | software |
| Weight arena and repacking | #15 | software |
| Device backend: registers, polling, timeout | #19 | software |
| HAL on the board in validate mode | #20 | software |
| Per-job overhead and re-profiling | #25 | software |
| Quantization and model evaluation | #26 | software |
| Q4_0 in the HAL (if chosen) | #31 | software |
| Robustness tests | #35 | software |

### 6.2 Hardware tasks

| Task | Issue | Track |
| --- | --- | --- |
| Interface spec | #9 | hardware and software |
| Golden model and test vectors | #10 | hardware |
| GEMV v1 in HLS | #12 | hardware |
| v1 bitstream, timing at 100 MHz | #17 | hardware |
| Standalone on-board accelerator test | #18 | hardware |
| One block per cycle, higher clock | #23 | hardware |
| Second HP port | #24 | hardware |
| ASIC synthesis flow | #27 | hardware |
| Q4_0 kernel (if chosen) | #30 | hardware |
| Power estimate | #33 | hardware |
| Area estimate and MRD compliance table | #34 | hardware |

Platform tasks: repository layout and submission checks (#4), first autograder push (#5), tutorial
bring-up (#6), Vivado Tcl flow (#7), bitstream load script (#8), DDR reader test (#16), performance model
(#22), gates and final submission (#21, #28, #29, #38), final PRD and documentation (#39), slides (#40).

### 6.3 Tools

| Tool | Version | Use |
| --- | --- | --- |
| Vitis HLS | 2022.2 | Accelerator C++ to RTL, C simulation, co-simulation, IP export |
| Vivado | 2022.2 | Block design, implementation, bitstream and hwh, timing and power reports |
| PetaLinux | 2022.2 | Only if the boot-time flow is needed (fallback) |
| AArch64 cross-compiler | Xilinx 2022.2 | Board builds of llama.cpp and tests |
| Synopsys Design Compiler | R-2020.09 with FreePDK45 (Nangate) | ASIC area, timing, power |
| PYNQ | 3.0.1 on the board | Run-time bitstream loading |
| Course benchmark harness | Lab 1 `llama-bench` | Speed and score |
| Python 3, `gguf-py` | 3.11 on the hosts | Test vectors, performance model, lint |
| GitHub, Classroom 50 | n/a | Reviews, lint check, submission |

---

## 7. Constraints

| Constraint | Value | Consequence |
| --- | --- | --- |
| DDR | 2 GB total, about 1.7 GB available after boot, no swap [M] | Model plus pinned arena must fit (R-F9); larger models only at 4 bits (R-O4) |
| Contiguous memory | CMA 128 MB; no boot change allowed on the grader's board | Weights live in 2 MB huge pages, not one contiguous buffer; v1 splits jobs at physical gaps (R-D5) |
| FPGA resources (ZU3EG) | 70,560 LUT, 141,120 FF, 360 DSP, 432 BRAM_18K [M, HLS report] | v1 uses 21% of LUTs [M, HLS estimate]; room for one wider datapath and a second port |
| Memory bandwidth | HP ports 128 bits each; DDR shared with the CPU | Speed is bandwidth-bound for Q8_0 [E]; measured by #16 |
| Grader | Loads only our bitstream, then runs the benchmark; model from a public URL with a hash; scores published once a day | No setup script, module or overlay (R-S9); model hosted publicly (R-S3) |
| Privileges | Root needed for the accelerator path [M, #11]; whether the grader gives it is not yet confirmed | CPU fallback always present (R-F5); answered by the diagnostic push (#5) |
| Numerics | IEEE FP32, no fused multiply-add, fixed summation order with `SOC_ACCEL_NACC` accumulators | Bit-exact simulation; CPU agreement only within tolerance (R-F3) |
| ASIC flow | Xilinx FP cores cannot be synthesized by DC | DesignWare substitutes for the estimate, stated (PLAN section 9.3) |
| Shared board | One Ultra96 for three people | Board etiquette, own directories, announce privileged steps; host-side tests for everything that does not need hardware |
| Tools | 2022.2 releases on the LRC servers; no GitHub Actions builds | Builds and tests run on the LRC machines and the board |
| Schedule | First design iteration by Nov 17, code due Dec 8, presentation Dec 10 | Cut line and freeze (section 8.3) |

---

## 8. Development plan

### 8.1 Resources

| Who | Track | Owns |
| --- | --- | --- |
| vinle0 | Software | Baselines, profiling, HAL, arena, validation, robustness |
| AayushMerchant | Hardware | Interface, golden model, HLS accelerator, bitstream, ASIC estimates, PRD |
| Capheuss | Platform | Repository and submission, Vivado flow, board bring-up, gates, performance model |

Hardware: one Ultra96 board (shared), LRC servers for tools. Everything else is in this repository.

### 8.2 Phases

| Phase | Content | Exit |
| --- | --- | --- |
| Concept and study | Lab 1 to 3 results, model choice, profiling | PLAN.md (done) |
| Specification | PRD, interface spec, golden model | This document; INTERFACE.md and the golden model (done, in review) |
| Hardware design | GEMV v1 in HLS, then bitstream | C simulation and co-simulation pass (done); timing closed at 100 MHz |
| Code development | HAL, arena, device backend | Host tests pass with the software backend |
| Integration and verification | On-board tests, validate mode, benchmark both modes | Gate G1: accelerated benchmark run completes |
| Optimization | Bandwidth (wider datapath, second port, clock), model and quantization choice | Gate G2 (Nov 23), G3 (Nov 29) |
| Freeze and measurement | Final verification ladder, final metrics, ASIC estimates | Freeze Dec 7, submission Dec 8 |

### 8.3 Schedule

| Date | Milestone |
| --- | --- |
| Fri Nov 13 | M0: CPU-only pipeline proven and pushed to the autograder (#1, #5); GEMV v1 passes C simulation (done, #12) |
| **Tue Nov 17** | **M1: first design iteration**: accelerated `llama-server` completes the benchmark in both modes; PRD draft done |
| Mon Nov 23 | M2: gate G2, model and quantization decision; first ASIC synthesis numbers |
| Sun Nov 29 | M3: gate G3, last feature; performance, power and area model with real numbers |
| Mon Dec 7 | M4: freeze |
| **Tue Dec 8** | **M5: final submission** |
| Thu Dec 10 | M6: presentation, slides, peer reports |

Cut line if M1 slips: the two-port bandwidth measurement and the hardware chunk table go first, never
the end-to-end run. v1 may run with partial offload or job splitting.

### 8.4 Critical success factors

1. **A working end-to-end path early.** The CPU-only submission and the first accelerated run come before
   any optimization, so there is always a valid submission.
2. **Bandwidth, not arithmetic, decides speed.** Beating four NEON cores at full speed (R-D1) needs more
   weight bandwidth (second port, Q4_0) than the CPU uses. Measured early by the DDR reader test (#16).
3. **Pinned memory without boot changes.** Proven: 800 MB with verified physical addresses on a quiet
   board [M, #11]. Watch-outs: a busy board grants far less, and pages can land in CMA.
4. **The grader's environment.** Root for our process and how `llama-server` is built are answered by
   the first autograder push; the CPU fallback covers the worst case.
5. **Numerical agreement.** Validate mode and score comparison at every pass keep accuracy (R-F3, R-F4).
6. **ASIC estimates on time.** The DC flow starts on the v1 RTL in week 2, not at the end (#27).
7. **One shared board.** Host-side tests for everything that does not need hardware, and announced
   board use.

---

## Appendix: checklist against the PRD overview (`prd_overview.pdf`)

| Item the overview asks for | Where |
| --- | --- |
| What must be done to complete the project | Sections 1 and 3 |
| All requirements clearly defined | Section 3 |
| High-level features | Sections 2.1 and 3.4 |
| Prioritized list of requirements and features, with a delivery time frame | Section 3 (priority, issues); section 8.3 (dates) |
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
