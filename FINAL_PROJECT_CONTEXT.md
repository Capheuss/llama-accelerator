# ECE382M SoC Design — Final Project Context

This repository (`Capheuss/llama-accelerator`, private) is the **final project
repository**: a modified llama.cpp, which is the form the deliverable must take. It is
checked out as the `FinalProj/` submodule of the course lab repo
`Capheuss/ECE382M-SOC-DESIGN-2026` (private). All lab work lives in the parent,
so `../` from here is the lab repo root.

Last updated: 2026-12-07 (final submission recorded).

> Team rules for branches, pull requests, lint and verification are in [AGENTS.md](AGENTS.md).
> Upstream's `CONTRIBUTING.md` governs contributions to ggml-org/llama.cpp and does not apply here.

## Source documents (read these first)

| Path (relative to this repo) | Contents | Status |
| --- | --- | --- |
| `project-documents/SoC_FinalProject_Reqs.pdf` | Final project spec (summarized below; the PDF is authoritative) | Present |
| `../Lab1/docs/` | `SoC_Lab1_Reqs.pdf` (handout), `Lab 1 SoC.pdf` (our report) | Present |
| `../Lab1/llama-bench/` | Course benchmark harness (`benchmark.py`, `bench/`, datasets). See "Benchmark harness" below | Present |
| `../Lab2/docs/` | `SoC_Lab2_Reqs.pdf` (handout), `Lab 2 SoC_team2.pdf` (our report), `results/` | Present |
| `../Lab3/docs/` | `SoC_Lab3_Reqs.pdf` (handout), `SoC_Lab3Report_Team2.pdf` (our report), `LLAMA_QEMU_SIMULATION.md`, `results/` | Present |
| `../Ultra96_tutorial.pdf` | Course "Ultra96 development board tutorial" the spec refers to (board flow, HW/SW communication) | Present |
| `submission.json`, `submission.schema.json`, `scripts/make_submission.py` | Course submission format, schema and generator | Present |
| `project-documents/PLAN.md` | Team design plan, milestones and decisions | Present |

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
    **Resolved 2026-11-11:** they are now readable from the `crodolph` account (owner `jboyle`,
    group `soc`, dated 2026-10-27), and `cmp` shows all three are byte-identical to the copies
    in this repo (`submission.json`, `submission.schema.json`, `scripts/make_submission.py`).
    Re-run that `cmp` if the course announces a schema change.
    **Extended 2026-11-13:** the grader now accepts an optional `kernel` block (below), which the
    course copies do not have yet. Our `submission.schema.json`, `scripts/make_submission.py`
    (`--ko`, `--dtbo`, `--no-kernel`) and `scripts/check_submission.py` add it, so `cmp` against
    the course copies no longer matches, by design. Take the course's version when it is updated.
  - **`submission.json` at the final submission (master `049589a8`, 2026-12-07):** the model is
    gen-L1nm-ow8 Q4_0 (one layer, ours), pinned to Hugging Face commit `6fa638c6`, 1,984,768 bytes,
    SHA-256 `05b4f846…0ffd`; the bitstream is `soc/overlay/llama_accel_v4_A16Q4_kv8_wq1024.{bit,hwh}`;
    the kernel block names `soc/driver/soc_accel.{ko,dtbo}`. `scripts/check_submission.py --model`
    downloads and verifies the model. Every earlier submission is in `soc/model/models.md`
    (the first, iteration 0, was Qwen2.5-0.5B-Instruct Q8_0, CPU only).
  - The autograder runs the **Lab 1 benchmark scripts** on the **`main` branch** of the
    Classroom 50 repo, scoring speed and task accuracy against other teams. Push to any other
    branch to skip grading. A run must finish within **1 hour**, not counting download and build
    (raised from the spec's 30 minutes; course discussion, 2026-11-12). Scores are
    published daily.
  - **Results:** <https://github.com/ECE382M-20/results> (public). `README.md` has the Pareto plot
    and each team's fastest passing run, `summary/` has `leaderboard.json` and `results.csv`, and
    `results/group-N/` has each team's runs. Ours appear under `results/group-2/` once graded; the
    first push (master `334bc973f`, 2026-11-12) was not listed yet when this was written. Record each
    score, with the commit it graded, on the issue for that submission.
  - **Graded-path constraints (course administrators and course discussion, 2026-11-12):**
    - We get **no sudo** and no setup step: the grader loads our `.bit` and `.hwh` as a PYNQ
      overlay, and nothing else unless `submission.json` asks for it.
    - **Kernel module and device tree overlay: allowed since 2026-11-13** (course staff, by email).
      Commit the `.ko` and `.dtbo` and add the optional block to `submission.json`:
      ```json
      "kernel": {
        "module_path": "driver/accel.ko",
        "module_sha256": "<64 lowercase hex>",
        "devicetree_path": "driver/accel.dtbo",
        "devicetree_sha256": "<64 lowercase hex>"
      }
      ```
      The grader then `insmod`s the module and applies the `.dtbo`. So a driver, an interrupt
      handler and driver-allocated DMA memory are possible on the graded path.
    - **The grader's kernel is ours (2026-11-13).** James (course staff): the grader runs "a pretty
      standard Pynq image for ultra96", with updates only on the Ubuntu side and the standard
      kernel. It is the same image version as our team board: Ultra96-PYNQ v3.0.1
      (`/boot/REVISION` `Release 2023_03_18 6fe74f6`), kernel `5.15.19-xilinx-v2022.1 #1 SMP Mon
      Apr 11 17:52:14 UTC 2022`, module vermagic `5.15.19-xilinx-v2022.1 SMP mod_unload aarch64`.
      Ubuntu updates do not touch the kernel, which is in `image.ub` on the boot partition. So a
      module built against our board's kernel loads on the grader.
    - **Order and lifetime (James, 2026-11-13):** the bitstream is loaded first, then the module
      is `insmod`ed and the overlay applied ("the other two steps are linked"). **The grader
      removes the module after the run.** So each graded run starts from a freshly loaded module,
      and the driver's remove path must leave nothing allocated for the next team.
    - **Board hygiene (James, 2026-11-16):** the grader now checks for modules left loaded and
      flags any module a team loads itself; the ones it inserts it also removes. Ours is inserted
      by the grader from `submission.json`, so this does not affect it. Before every run it also
      drops caches and compacts memory, and staff removed unneeded tasks to free memory. That
      moves the movable pages borrowed from CMA, so large `dma_alloc` buffers allocate faster and
      more reliably. It cannot move immovable driver pages (the ~10 MB measured on our board, see
      the page map below), so the several-buffer arena is still needed. Our driver leaks rather
      than frees if the IP is still busy 2 s into removal (only after a job timeout); on the
      grader that would cost later teams CMA until a reboot.
    - **`llama-server` itself runs as root.** So `/dev/mem`, huge pages and `/proc/self/pagemap`
      work from inside it, and it may allocate contiguous CMA regions.
    - The accelerator must be a **bus master** that does the work from DDR on its own, and all of
      its software must be inside the `llama-server` that the benchmark builds and runs
      (`benchmark.py`). Polling is fine for both DMA and accelerator completion: the CPU is idle
      while the accelerator works, apart from setting up each job.
    - **Build:** the grader runs the default CMake flow of our repository: our `CMakeLists.txt`
      defaults, no extra defines. Anything that must be on in the graded build has to default ON.
    - PLAN.md sections 5.4, 6 and 13 have the effect on the design.
  - **How the grader runs us [M, from its own logs in the results repository, 2026-11-12]:**
    each published run (`results/group-N/<commit>.json`) keeps the grader's environment and a
    log excerpt. group-9's run at `480ea321` started:
    `/home/xilinx/grader/jobs/<job>/llama-server -m /home/xilinx/grader/models/<sha256>_<name>.gguf -t 1 -tb 1 --host 127.0.0.1 --port 8080 --no-warmup`.
    - It is the Lab 1 harness: `llama-server` over HTTP, chat mode (`/v1/chat/completions`).
    - **One core at 300 MHz** (the MRD configuration, confirmed by the course 2026-11-12), and
      the harness passes one thread (`-t 1 -tb 1`). No warm-up run.
    - The server took 75.7 s to become ready, against the 300 s boot timeout.
    - The model is fetched once into a cache named by its SHA-256.
    - The grader loads our bitstream using the `.hwh` (`hwh_used`) and applies its clocks: group-9's
      `fclk0` came up at 187.5 MHz. It also records the IP blocks and the board temperatures.
    - An accelerator inside `llama-server` reaches the PL there: group-9's bitstream has `gemv_0`
      and `attn_0`, and scored 41.5 at 7.30 tok/s.
    - The log is the harness's stdout only (`"source": "stdout"`). The server's stderr and files it
      writes in the job directory (such as `soc_diag.txt`) are not published, but the staff shared
      ours on request (next item).
  - **Our first graded run [M, log and `soc_diag.txt` from the course staff, 2026-11-13]:** job
    `group-2-334bc973-15`, the CPU-only submission (#5). It built from source (about 8 minutes),
    the server was ready in 41.6 s, and it then **timed out at the 1-hour limit** with no score:
    - 22 of 50 items done: HellaSwag 20/20 (mean score 0.349), ARC-Easy 2/20. They took 97 to
      226 s each, 160 s on average, so all 50 would need about 2.2 hours. **Finishing in time needs
      at least 2.25x the CPU-only speed**, before any margin. group-9 averaged about 12 s per item.
    - Items far longer than 60 s still scored, so the grader does not enforce the public harness's
      60 s per-item timeout. The 1-hour run limit is what binds.
    - The process: `USER`/`HOME` `root`, `PWD` `/home/xilinx/grader`. Its grandparent is the
      grader's agent, `uvicorn agent.server:app` in the PYNQ venv.
    - The CPU: 1 of 4 cores online, at 299999 kHz, governor `userspace`.
    - Memory:
      - `MemTotal` 2,034,432 kB, `MemAvailable` 1,620,424 kB.
      - **`CmaTotal` 1,048,576 kB (1 GB), `CmaFree` 267,160 kB.** Our team board had 128 MB; it
        now matches, with `cma=1024M` (2026-11-13, see the team-board item below). `CmaFree` is
        not the usable limit: idle CMA is lent to movable pages (such as the model's page cache)
        and migrated back on demand.
      - `HugePages_Total` 0 (none reserved), `Hugepagesize` 2048 kB.
    - Access: `nr_hugepages` and `nr_overcommit_hugepages` writable, `/dev/mem` and
      `/proc/self/pagemap` open, `/dev/dma_heap` has `reserved` and `system`.
    - `fpga_manager`: `operating`.
  - **Decided:** all development happens here (`Capheuss/llama-accelerator`) on branch `dev`.
    `master` is the release branch: a reviewed pull request from `dev` into `master` is a
    submission. The `Submit` workflow then validates `submission.json` and pushes that commit,
    with full history, to `main` of the Classroom 50 repo
    (`ECE382M-20/ece382m-20-fa26-project-group-2`). Nobody pushes to Classroom 50 by hand.
    `gh student submit` (from `foundation50/gh-student`) only commits and pushes to the default
    branch, so the workflow's push replaces it. Rules are in [AGENTS.md](AGENTS.md) section 1.

## Lab repo layout (paths relative to this repo, i.e. `../`)

The parent repo has one folder per lab, each with its handout and report in `docs/`.
Lab2 and Lab3 are ordinary folders in the parent, and `FinalProj` (this repo) is its only submodule.

| Path | What it is |
| --- | --- |
| `../Lab1/` | Lab 1: `docs/` (handout + report) and `llama-bench/` (benchmark harness, extracted from `llama-bench.tar.gz`) |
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

**Lab 1 (stock llama.cpp, CPU only, on the real Ultra96).** From `../Lab1/docs/Lab 1 SoC.pdf`:

| Model (Qwen2.5-0.5B-Instruct) | Benchmark score | Decode tok/s |
| --- | ---: | ---: |
| Q8_0 | 51.4 | 5.40 |
| Q3_K_M | 48.5 | 5.95 |
| Q2_K | 48.1 | 5.57 |

- The thread count isn't stated. The harness defaults to all 4 A53 cores, with NEON SIMD enabled.
- Also tried, with no scores reported: LiquidAI LFM2.5-230M Q4_0 (149 MB; attention plus
  conv1d layers) and Supra2-100M-Instruct F16 (203 MB).
- gprof profile of Qwen2.5-0.5B Q8_0: **`ggml_vec_dot_q8_0_q8_0` takes 89.6% of runtime**
  (27.2 M calls). Next are `ggml_compute_forward_mul_mat` at 1.3% and `flash_attn_ext` at 1.1%.
  This is why Labs 2–3 accelerated that kernel.
- Implications:
  - The CPU baseline already beats the MRD targets (0.5 tok/s, score 20) on the
    board. The project is competitive, so the accelerator has to beat 4-core NEON in practice,
    not just exist.
  - The MRD's "single A53 at 300 MHz" ASIC target differs from the board (4× A53
    at about 1.2–1.5 GHz). The performance model has to bridge the two.
  - Lab 3 validated with TinyStories, a base model with no chat template. Its benchmark
    score would be poor, so the final model must be an instruct model.

## Benchmark harness (`../Lab1/llama-bench/`; read the code, it is short)

- `python3 benchmark.py --llama-server <bin> --model <gguf> [--threads N] [--server-args=...]`.
  The harness **launches and kills `llama-server` itself** on 127.0.0.1:8080 with
  `-t N -tb N --no-warmup`, so it runs **on the board** next to the server
  (Python 3 required there). It uses `/proc` for process checks and peak RSS. `--threads` defaults to `os.cpu_count()`.
- **The final deliverable must build `llama-server`, not just `llama-cli`.** The Lab 3 HAL
  only built `llama-cli`. The course provides a prebuilt `bin/llama-server`, but we must
  ship our accelerated build.
- Quality suite: 50 items: 20 HellaSwag, 20 ARC-Easy (first-token letter probabilities,
  rectified Brier skill) and 10 IFEval-style (generated text, fraction of constraints met). Total
  out of 100. This is the "accuracy score" in the MRD.
- A model with a chat template uses `/v1/chat/completions`. Otherwise the harness falls back to `/completion`
  and warns. It also warns about reasoning models. Use a non-reasoning instruct model.
- Speed: `decode_tok_s` = total generated tokens / total `predicted_ms` from the server's
  `timings` block. Also reported: prefill tok/s, TTFT, load time and peak RSS (the board has 2 GB).
- In the public harness **each item times out after 60 s and scores 0**, and the hard boot timeout is 300 s. The
  grader does not enforce the 60 s item limit: our graded items took up to 226 s and still scored (above). IFEval
  items generate up to 256 tokens, so slow decode costs quality points as well as speed. The whole run must finish in
  1 hour, not counting download and build (the spec said 30 minutes; raised on 2026-11-12); our CPU-only run did
  not.
- Item selection uses a fixed seed (42) over `data/public/`. The autograder's `run.sh` uses a
  `private` split and calls `benchmark.py` with `--chat/--url/--launch-cmd`, plus a per-team
  `submissions/<team>/serve.sh` that starts llama-server on `$PORT`. **This `benchmark.py`
  doesn't accept those flags**, so the autograder's version differs. Confirm with the course
  staff what the grader actually runs, and how `submission.json` maps onto it.
- `tools/mock_llama_server.py` is a mock server for testing the harness without a model.

## This repo's state

- **Final submission (2026-12-07): iteration 12, master `049589a8`, graded 23.0 at 1,832.10 tok/s**
  (gen-L1nm-ow8 on the v4 A16Q4 engine); iteration 11, the same hardware with gen-L2nm-ow8, graded
  32.9 at 1,455.21 tok/s. Both are on the course leaderboard's frontier. The design is recorded in
  `soc/model/final_design.md`, the submissions in `soc/model/models.md`, the build and run steps in
  `soc/README.md`. The notes below are from the project's start.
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
  That is new work. Base it on the course tutorial, `../Ultra96_tutorial.pdf`.
- **Team Ultra96 board** (hostname `pynq`, kernel `5.15.19-xilinx-v2022.1`): from
  `koopa.ece.utexas.edu`, run `ssh ultra96`. That is an alias in `~/.ssh/config` for
  `xilinx@100.122.238.112:33556`, with key login. Koopa has no system Tailscale, so the alias
  goes through a user-space `tailscaled` (`--tun=userspace-networking`, socket
  `/misc/scratch/crodolph/tailscale-run/tailscaled.sock`) via
  `ProxyCommand tailscale nc %h %p`. The daemon stops when koopa reboots. If `pgrep tailscaled`
  shows nothing, or the board doesn't answer, ask the user before restarting it.
- **Team board CMA is 1 GB, like the grader's (2026-11-13):** the kernel image has
  `CONFIG_CMA_SIZE_MBYTES=128`, so `/boot/uEnv.txt` on the boot partition (`mmcblk0p1`) sets the
  whole kernel command line, the original one plus `cma=1024M`:
  `bootargs=root=/dev/mmcblk0p2 rw earlyprintk rootfstype=ext4 rootwait devtmpfs.mount=1 uio_pdrv_genirq.of_id="generic-uio" clk_ignore_unused cma=1024M`.
  `boot.scr` imports that file if it exists; nothing else on the boot partition changed (copy
  of `boot.scr` in `~/crodolph/boot-backup-20261113/` on the board).
  - At boot: `cma: Reserved 1024 MiB at 0x000000003d800000`, so the region spans about
    0x3D800000 to 0x7D800000, inside the 2 GB of DDR the HP ports address.
  - [M 2026-11-13, `soc/sw/cma_alloc_test.py` (run as root), one buffer at a time from `/dev/dma_heap/reserved`, with
    `hls_macc` loaded, **idle board, one run each**]: 128 MB in 0.04 s, 512 MB in 0.17 s, **700 MB in 0.27 s**, and 960 MB
    failed with `-EBUSY`, which means some pages in the region could not be migrated. A likely
    holder is XRT, which logs that it allocates from CMA when a bitstream loads (`[drm] ... Will
    allocate memory from CMA`); not confirmed. The usable maximum lies between 700 and 960 MB.
  - [M 2026-11-13 22:28 UTC, under grader-like load, `hls_macc` loaded, the submission's Qwen2.5-0.5B
    Q8_0 GGUF on the board]:
    - Model read into page cache (`CmaFree` 366 MB): **700 MB in 0.72 s**.
    - `llama-server -m <qwen> -t 1 -tb 1` running, ready, about 990 MB resident (`CmaFree`
      227 MB, close to the grader's 267 MB): **700 MB in 1.23 s**. The server kept running.
    - The allocation reclaims file cache to make room: `Cached` fell from 874 to 412 MB, likely
      including some of the model file's pages, which are reread from disk if needed. With the
      weights copied into the buffer, the CPU no longer needs those for the copied tensors.
    - After the server stopped, `CmaFree` was back to 884 MB: nothing stays held.
  - **The region fragments over uptime, so 700 MB is no longer allocated as one block** [M
    2026-11-14 02:15 UTC, board up 4.9 h, after a day of bitstream loads; #64]:
    - 700 MB failed from both `/dev/dma_heap/reserved` and our driver (`cma_alloc ... ret: -16`,
      busy), with 795 to 931 MB of CMA free. The driver got 64 and 256 MB but not 512 MB.
    - A page map of the region (`/proc/kpageflags`): 929 MB free, 83 MB movable file and process
      memory, and about 10 MB of pages that look immovable, with no page flags, the usual sign of
      a driver's allocation. They sit at the bottom of the region, in clusters near 0x56C00000
      and 0x66C00000, and scattered through the top 150 MB. The largest stretch without them was
      391 MB. The owner cannot be named from user space (no CMA debugfs on this kernel); XRT,
      which logs that it allocates from CMA at every bitstream load, is a likely candidate.
    - Those pages cannot be moved or reclaimed by user space (compaction and dropping caches only
      touch movable memory); only their owner can free them, or a reboot. A driver that frees on
      removal returns its pages: ours does (CmaFree recovered in every board-test cycle, and
      allocations reused the same address).
    - So the design places the weights in **several buffers**, 128 MB first and halving on failure,
      with matrices split by rows across them (PLAN.md section 5.4). The grader's board loads a
      bitstream for every team's job, so it is likely at least as fragmented.
    - How much that is, in Q8_0 with scales (1.0625 bytes per weight; #3's tensor tables): model M's
      197 matrices are about 309 MiB in the accelerator's record layout (307 MiB as ggml stores
      them; INTERFACE.md 3.1), the largest its output projection at about 60 MiB, so every
      matrix fits whole in one 128 MB buffer and none is split. Qwen2.5-0.5B's 169 are about
      500 MiB; its output projection, about 138 MiB, is the one matrix over 128 MB. The 700 MB used
      in the tests is Qwen's whole GGUF file, an upper bound for both.
  - To undo: `sudo rm /boot/uEnv.txt` and reboot. If the board does not boot, delete
    `uEnv.txt` from the SD card's FAT boot partition on any computer.
- **Never load a bitstream while `/dev/soc_accel` is open** (a `llama-server` or test using our
  driver is running). When that process exits, the driver reads `AP_CTRL` at the old register
  address, and with a different design, or none, in the PL, that read can hang the bus. Stop the
  process first, or check `fuser /dev/soc_accel` (soc/sw/BRINGUP.md section 4.2).
- Board etiquette: the board is shared by the team. Read-only inspection (uname, nproc,
  memory, installed packages, existing files) is fine. **Ask before** loading bitstreams or overlays,
  inserting kernel modules, rebooting, installing packages, or deleting or overwriting files.
  Use your own working directory on the board.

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

- **Save and reference all files under `/misc/scratch/crodolph`, never the home directory**
  (`/home/ecelrc/students/crodolph`). Home has a 2 GB quota that is already full. This includes
  builds, models, logs, venvs, caches and downloads. If a tool defaults to `~`, point it
  at scratch.

- Commit or push only when the user asks. Commits and PRs carry only the human author's name:
  **no AI attribution lines**, for anyone on the team (see AGENTS.md).
- Run long jobs (HLS, Vivado implementation, co-simulation, cross-builds) in the background with
  a log file the user can tail.
- Separate verified results from claims. C simulation, HLS synthesis, co-simulation,
  Vivado implementation, on-board runs and autograder scores are separate checks.
  Say which ones actually ran.
