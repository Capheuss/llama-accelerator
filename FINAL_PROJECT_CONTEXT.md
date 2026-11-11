# ECE382M SoC Design — Final Project Context

This repository (`Capheuss/llama-accelerator`, private) is the **final project
repository**: a modified llama.cpp, which is the form the deliverable must take. It is
checked out as the `FinalProj/` submodule of the course lab repo
`Capheuss/ECE382M-SOC-DESIGN-2026` (private). All lab work lives in the parent,
so `../` from here is the lab repo root.

Last updated: 2026-11-10.

> Upstream's `AGENTS.md` / `CONTRIBUTING.md` govern contributions to
> ggml-org/llama.cpp and say themselves that they don't apply to private forks or other repos.
> They don't apply to this project. Follow this file and the course spec instead.

## Source documents (read these first)

| Path (relative to this repo) | Contents | Status |
| --- | --- | --- |
| `project-documents/SoC_FinalProject_Reqs.pdf` | Final project spec (summarized below; the PDF is authoritative) | Present |
| `../Lab1/docs/` | Lab 1 instructions + submitted report (+ benchmark scripts if supplied) | To be added — **`../Lab1/` has no code yet** |
| `../Lab2/docs/` | Lab 2 instructions + submitted report | To be added |
| `../Lab3/docs/` | Lab 3 instructions + submitted report | To be added |

The lab reports record measured results, design rationale and grader-facing
claims, and the lab READMEs only partly cover them. If a report and a README
disagree, flag the conflict instead of picking one. If a folder is still empty, say so
and don't guess what it would contain.

## Final project spec (summary of `SoC_FinalProject_Reqs.pdf`)

- **Due 2026-12-08.** Team project with design reviews and an in-class final presentation.
  Slides go to Canvas, code to Classroom 50, plus an individual peer-contribution report.
- **Goal:** HW/SW co-design of a low-power, real-time edge-LLM SoC: an ARM core, memory
  and custom accelerators, prototyped on the **Ultra96** (ARM+FPGA) board.
- **Activities:** write a PRD; profile LLMs and choose one suited to the edge (cf. Lab 1);
  profile llama.cpp for bottlenecks and optimize the software (Lab 1); partition between ARM and
  accelerator (Lab 3); verify against the target spec (Labs 1, 3); synthesize the
  accelerator to RTL (Lab 2); prototype it on the FPGA; build and optimize the HW/SW
  communication (Lab 3 + board tutorial); co-verify; build a high-level performance and
  power model; estimate timing, area and power against the MRD.
- **Final-phase tasks:** integrate, optimize and prototype on the ARM+FPGA board.
  Accelerating functions other than the dot product is allowed, driven by profiling.
  Interface and optimize the communication architecture. Run the rest of the work on the ARM.
- **MRD targets:** ASIC in 45 nm or 32/28 nm with a single Arm A53 at 300 MHz plus accelerators.
  - Decode speed **≥ 0.5 token/s**
  - Benchmark accuracy score **> 20.0**
  - Accelerator area **≤ 0.5 mm²**
  - Additional accelerator power **< 100 mW**
- **Submission / autograder:**
  - Submit to Classroom 50 as a **modified llama.cpp repository** that includes all modified
    llama.cpp code, HLS/RTL files, Vivado files, the FPGA bitstream (`*.bit`) and the hardware
    handoff (`*.hwh`).
  - A top-level **`submission.json`** must point to the chosen `*.gguf` model and the bitstream.
    The course provides an example, a generator and a schema on the LRC machines:
    `/home/projects/gerstl/ece382m/project/{submission.json,make_submission.py,submission.schema.json}`.
    These were *not readable* from the `crodolph` account on 2026-11-10 (permission denied),
    so they need checking from the right account or host.
  - The autograder runs the **Lab 1 benchmark scripts** on the **`main` branch** of the
    Classroom 50 repo, scoring speed and task accuracy against other teams. Push to any other
    branch to skip grading. Every benchmark must finish within **30 minutes**. Scores are
    published daily.
  - **Decided:** all development happens here (`Capheuss/llama-accelerator`, branch `master`).
    When development is done, the result is copied into the Classroom 50 repo on `main`.
    Don't plan around the branch or remote mismatch. Make sure the tree stays
    self-contained enough to copy over (submission.json paths, bitstream and hwh included).
    Broken links and paths left over from the reorganization will be fixed later. Don't treat them as tasks.

## Lab repo layout (paths relative to this repo, i.e. `../`)

The parent repo has one folder per lab, each with its handout and report in `docs/`.
Lab2 and Lab3 are ordinary folders in the parent, and `FinalProj` (this repo) is its only submodule.

| Path | What it is |
| --- | --- |
| `../Lab1/` | Lab 1 (LLM selection and profiling, benchmark scripts). Only `docs/` for now |
| `../Lab2/part3/` | Standalone scalar C extraction of `ggml_vec_dot_q8_0_q8_0` (`quants_modified.c`) plus testbenches. This is the golden reference. |
| `../Lab2/part5/` | Vitis HLS float and fixed-point kernels |
| `../Lab2/part6/` | HLS optimization variants V1/V2/V3 (pipeline / unroll / partition) |
| `../Lab2/hls_common.mk`, `../fp/` | Shared HLS make settings and floating-point C-model libraries |
| `../Lab3/part3/dot_product/` | SystemC PIO accelerator + `zynqmp.cc` platform top |
| `../Lab3/part3/dot_product_dma/` | SystemC DMA accelerator, platform, testbench, Linux driver `dp_accel_dma.ko` |
| `../Lab3/part3/timing/` | Compute-cycle lookup measured from Lab 2 V3 |
| `../Lab3/part4/vec_dot_hal/` | HAL: local `ggml-cpu.c` overlay + CMake that cross-builds ARM `llama-cli` (DMA/PIO/CPU) |
| `../Lab3/IMPLEMENTATION_WALKTHROUGH.md` | Detailed Lab 3 design walkthrough (registers, address maps, layout, IRQs) |
| `../Lab3/validate_lab3.py` | End-to-end CPU vs PIO vs DMA generated-text comparison |
| `ultra96_toolchain.cmake` (this repo) | CMake toolchain for the Xilinx 2022.2 AArch64 cross-compiler |

## What the labs established (from the repo; check against the reports)

**Kernel.** Q8_0 dot product. Each `block_q8_0` is 34 bytes: an FP16 scale `d`
(raw binary16 bits) and `int8 qs[32]`. For each block: an integer dot product, times
both decoded FP32 scales, accumulated into one float. `n` is a multiple of 32.

**Lab 2 (HLS).** `xczu3eg-sbva484-1-e` (Ultra96), 10 ns (100 MHz), Vitis HLS 2022.2.
Part 6 results on a 4,096-element vector:

| Metric | V1 (II=1) | V2 (unroll 2, 2 banks) | V3 (unroll 4, 4 banks) |
| --- | ---: | ---: | ---: |
| LUTs / FFs / DSPs | 1,739 / 5,106 / 9 | 1,769 / 5,121 / 9 | 1,834 / 5,119 / 10 |
| Latency (µs) | 76.83 | 56.35 | 46.11 |
| Throughput (vectors/s) | 13,014 | 17,743 | 21,683 |

All three passed 7,803 cases in C simulation and co-simulation. The HLS clock estimate was 6.675 ns, and post-route
timing was never measured, nor was a bitstream built or run on the board. Open issue: the Part 5 float
tree-reduction kernel exceeds the 0.001% tolerance on random case 7744.

**Lab 3 (virtual platform, not real hardware).** QEMU ARM Linux co-simulated with SystemC
at a 1,000,000 ns sync quantum. The accelerator sits at `0xa1000000`.

- PIO: scratchpad and control registers.
- DMA: bus master on `S_AXI_HP0_FPD`, interrupt on PL IRQ 5 (GIC 126), 64 KiB shared DDR buffer.
  It batches eight GEMV rows, reuses the activation, coalesces reads up to 4 KiB, and double-buffers the weight banks.
  Compute timing comes from Lab 2 V3.
- HAL: replaces upstream `ggml-cpu.c` with a local copy that routes Q8_0 dot products to the
  accelerator. Other formats stay on the CPU. A hardware failure aborts instead of falling back.
- Validation: TinyStories 3M Q8_0, "Once upon a time", 10 tokens, greedy, seed 1, 1 thread,
  ctx 512. CPU, PIO and DMA transcripts are compared.
- Extra credit claimed: 3(f) (HP0 load/store) and 4(c) (batching, reuse, coalescing, overlap).
  Measured CPU/PIO/DMA timings were still owed to the report.

**Lab 1.** Per the spec: LLM selection, profiling and the benchmark scripts the autograder uses.
No Lab 1 code is in either repo yet. Get the details from `../Lab1/docs/`.

## This repo's state

- Created 2026-11-10 from the latest ggml-org master (`aa75ff323`) merged with our
  `ultra96_toolchain.cmake` commit. No fork link and no upstream remote. Bring in upstream fixes only by
  deliberate cherry-pick.
- **The Lab 3 HAL build is currently broken (expected).** `../Lab3/part4/vec_dot_hal/CMakeLists.txt`
  checks that upstream `ggml-cpu.c` matches the old d25aae84 SHA-256 (`7b451e65…`), and the
  file has since changed (+88/−64). In this repo the accelerator path can be built
  directly into `ggml/src/ggml-cpu/` instead of the CMake overlay. That decision
  belongs in the plan. d25aae84 is still in history.
- After changing this repo, commit here, then bump the submodule pointer in the parent.

## Environment / tools

- ECE-LRC Linux hosts. Xilinx/Vitis/Vivado 2022.2 under `/usr/local/packages/Xilinx_2022.2/`.
  SystemC 2.3.4, AArch64 cross-compiler, guest kernel tree for driver builds.
- Lab 3 QEMU images go in `../Lab3/images/linux` and GGUF models in `../Lab3/part4/models` (both git-ignored).
- There is no board flow yet (Vivado block design, bitstream, `.hwh`, real Linux driver on the Ultra96).
  That is new work. The spec refers to the course "Ultra96 development board tutorial".

## Team and issue tracking

- Team on GitHub: `Capheuss` (repo owner), `vinle0`, `AayushMerchant`. All three have
  access to this repo and the parent.
- Track work as GitHub issues on **this repo**. Pass `-R Capheuss/llama-accelerator` to every
  `gh` command, because gh may otherwise resolve to the wrong repo.
- Each issue should be a self-contained piece of work that anyone on the team can pick up.
  Include context, concrete steps, acceptance criteria (what "done" means and how it is
  verified), dependencies ("Blocked by #N"), and links to the relevant files and docs.
- Group issues by design phase with labels and milestones. Leave them unassigned so team members
  can claim them. Don't @-mention people in issue bodies unless asked.

## Working conventions

- Commit or push only when the user asks. Commits and PRs carry only the user's name:
  **no Claude attribution lines**.
- Run long jobs (HLS, Vivado implementation, co-simulation, cross-builds) in the background with
  a log file the user can tail.
- Separate verified results from claims. C simulation, HLS synthesis, co-simulation,
  Vivado implementation, on-board runs and autograder scores are separate checks.
  Say which ones actually ran.
