# Final Project Plan: Edge-LLM SoC on the Ultra96

ECE382M.20 Fall 2026, Team 2. Due **2026-12-08**. Status: draft for team review, written 2026-11-10, revised the same day with the answers recorded in section 13.

> **Final status (2026-12-07).** This is the plan as written, with results added where they were measured. What was built: the whole model runs in the PL (the v4 A16Q4 engine with the A8 KV cache, `soc/overlay/llama_accel_v4_A16Q4_kv8_wq1024`), driven by the HAL in `ggml/src/ggml-cpu/soc-accel/` through `soc_accel.ko`, with our own small Q4_0 models instead of Qwen2.5-0.5B (section 4's starting point). The final submission is iteration 12, master `049589a8`: gen-L1nm-ow8, **graded 23.0 at 1,832.10 tok/s**; iteration 11 (gen-L2nm-ow8, the same hardware) graded 32.9 at 1,455.21 tok/s [M]. The record of the final design is `soc/model/final_design.md`, every submission is in `soc/model/models.md`, and the build and run steps are in `soc/README.md`. Where a section below states an intention that changed, those files are authoritative.

This plan covers what we build, why, in what order, and how we check it. Paths are relative
to this repo (`FinalProj/`); `../` is the lab repo. Every number is tagged:

- **[M]** measured by us (source given).
- **[E]** estimate or inference. Treat as a hypothesis until a task replaces it with a measurement.

Sources read: `FINAL_PROJECT_CONTEXT.md`, `project-documents/SoC_FinalProject_Reqs.pdf` (authoritative),
`../Ultra96_tutorial.pdf`, all three lab handouts and reports, `../Lab3/docs/results/`,
`submission.json`, `scripts/make_submission.py`, the two PRD references in `project-documents/`,
the public tutorial repo `github.com/gerstl/Board_demo`, `../Lab1/llama-bench/`, `../Lab2/part6`, `../Lab3/part3`, `../Lab3/part4/vec_dot_hal`, and a
read-only inspection of the team board on 2026-11-10.

---

## 1. Summary of the plan

1. **Model:** start with Qwen2.5-0.5B-Instruct **Q8_0** (score 51.4, 5.40 tok/s CPU-only [M, Lab 1]).
   It is the course baseline, it already clears the accuracy target, and the Lab 2/3 kernel handles it.
   Decide on Q4_0 at the first optimization gate (section 4).
2. **Partition:** move the accelerator boundary from one dot product to a **whole matrix-vector
   product (GEMV)**. The accelerator reads weights straight from DDR as an AXI master. The CPU never
   copies weights per call. Everything else stays on the ARM.
3. **Software:** put the HAL **in-tree** under `ggml/src/ggml-cpu/soc-accel/`, with one hook in
   `ggml_compute_forward_mul_mat`, behind a CMake option, with CPU fallback. Retire the Lab 3 overlay
   and its hash check.
4. **Board flow:** run the course tutorial example unchanged first, then our IP with the same
   structure (HLS IP, AXI-Lite control on HPM0) plus an AXI master on HP0. A small kernel driver,
   which the grader loads with the bitstream, gives the HAL the weights' memory as several
   contiguous CMA buffers (not one block) and maps the registers; software polls for completion
   (section 5.4).
   Script Vivado in Tcl.
5. **Prove the pipeline first:** a CPU-only `llama-server` built from this repo goes through the
   benchmark on the board and through the autograder in the first days. The first design iteration,
   an accelerated end-to-end run, is due **Nov 17**, before any optimization.

The two findings that shape the plan:

- **In the MRD configuration the CPU alone probably misses 0.5 tok/s.** Lab 1 measured 5.40 tok/s
  with all four A53 cores at 1.2 GHz (confirmed). One core at 300 MHz is 16x less compute,
  so about 0.3 to 0.45 tok/s [E]. The accelerator is what meets the MRD speed target.
- **At full board speed, the CPU is already close to the DDR bandwidth limit for Q8_0.** 5.40 tok/s
  times about 0.49 GB of weights per token is about 2.7 GB/s of weight reads [E]. A Q8_0 accelerator
  that only matches that bandwidth will not beat four NEON cores. The competitive gain has to come
  from bandwidth: several HP ports, a tight repacked weight layout, and fewer bits per weight.
  This is the main technical risk, and week 1 includes an experiment to measure it.
  Measured (#16, `soc/model/ddr_bandwidth.csv`) [M]: the PL reads at most 3.84 GB/s from DDR, and one
  HP port at 250 MHz reaches it alone; four cores read 3.4 GB/s, and the graded single core at 300 MHz
  only 0.79 GB/s. So the PL can read 4.9 times as fast as the graded CPU, but only 13% faster than
  four cores.

---

## 2. Facts established

### 2.1 Board (read-only inspection, 2026-11-10) [M]

| Item | Value |
| --- | --- |
| SoC / CPU | ZU3EG, 4x Cortex-A53 r0p4, NEON (`asimd`), no `asimddp` (no int8 dot-product extension) |
| CPU frequency steps | 300, 400, 600, 1200 MHz; governor `userspace` |
| **Current state** | **CPU 0 only online, at 300 MHz** (the Lab 1 profiling setting; uptime 67 days) |
| Memory | 1986 MB total, about 1640 MB available, no swap |
| CMA | Was 128 MB (`CONFIG_CMA_SIZE_MBYTES=128`, no `cma=`). **Now 1 GB, like the grader's**, through `cma=1024M` in `/boot/uEnv.txt` (2026-11-13). A single 700 MB buffer allocated in 0.27 s after a reboot; after about five hours of uptime the region was fragmented and the largest single buffer was under 512 MB (#64), so the weights go in several buffers (FINAL_PROJECT_CONTEXT.md, section 5.4) |
| OS | PYNQ Linux 3.0 (Ubuntu 22.04 base), kernel `5.15.19-xilinx-v2022.1`, image "Ultra96-PYNQ 2023_03_18" |
| Python | 3.10.4; PYNQ 3.0.1 in `/usr/local/share/pynq-venv` (system `python3` cannot import it) |
| FPGA loading | `fpga_manager/fpga0` present; device-tree overlay configfs present; `CONFIG_OF_OVERLAY=y` |
| User-space I/O | `/dev/mem` usable (`CONFIG_STRICT_DEVMEM` off); `uio_pdrv_genirq` loaded with `of_id=generic-uio`; `/dev/dma_heap/{system,reserved}` |
| Kernel module builds | `/lib/modules/5.15.19-xilinx-v2022.1/build` exists; gcc 11.2, cmake, gprof on the board |
| `/boot` | `BOOT.BIN`, `image.ub`, `boot.scr`. **No `system.dtb` or `system.bit`**, which the tutorial's copy step expects |
| Disk | 47 GB free on `/` |
| Already on the board | `~/llama-server`, `~/llama-cli`, `~/llama-bench`, `~/models` (Qwen2.5-0.5B Q8_0 / Q3_K_M / Q2_K, LFM2.5-230M Q8_0, Supra2-100M F16, TinyStories), `~/prof_llama` (gprof output) |
| sudo | available with the board password (the team has it; not used yet) |

### 2.2 Host tools (koopa) [M]

Vitis HLS / Vivado / PetaLinux 2022.2; AArch64 cross-compiler; Synopsys Design Compiler
(`dc_shell` R-2020.09) and Cadence Genus 21.1 on the path; `FreePDK45` under `/usr/local/packages`.
`/home/projects/gerstl/ece382m/` has the Ultra96 BSP (`u96v2_sbc_base_2022_2.bsp`) and kernel trees.
The LRC servers (koopa, yoshi, kamek and others) share one storage partition, so files and installs
under `/misc/scratch` are visible from all of them. The tutorial's PetaLinux step names `yoshi`
and its local `/homework` disk; koopa has no `/homework`.

### 2.3 Lab results we build on

| Lab | Result | Status |
| --- | --- | --- |
| 1 | Qwen2.5-0.5B: Q8_0 51.4 / 5.40 tok/s, Q3_K_M 48.5 / 5.95, Q2_K 48.1 / 5.57 | [M] on the board, four cores at 1.2 GHz, run as the Lab 1 handout describes |
| 1 | gprof, 1 thread at 300 MHz (the handout's MRD emulation): `ggml_vec_dot_q8_0_q8_0` 89.2 to 89.6% of runtime. Next: `mul_mat` 1.3%, `flash_attn_ext` 1.0%, vocab load 1.0%, `swiglu` 0.4%, `vec_dot_f16` 0.3%, `quantize_row_q8_0` 0.2% | [M] `~/prof_llama/llama.perf` on the board and the report |
| 2 | V3 kernel: 4,096 elements in 4,611 cycles at 100 MHz (36 cycles per 32-element block), 1,834 LUT / 5,119 FF / 10 DSP; 7,803 cases pass C sim and co-sim | [M] HLS only; no post-route timing, no bitstream |
| 3 | PIO and DMA accelerator models, Linux driver, HAL with 8-row batching; CPU, PIO and DMA transcripts identical on TinyStories | [M] in QEMU/SystemC only; timing numbers are simulation artifacts |

Two things in these results matter for the design:

- **Lab 2 V3 is slower than the CPU it would replace.** 4,096 elements in 46.11 us is 89 M
  multiply-accumulates per second. One A53 at 300 MHz does roughly 200 M/s on this kernel [E, from
  the gprof run]. The arithmetic is reusable; the throughput has to rise by 10x to 50x.
- **Lab 3's data path copies every weight row through the CPU** into a shared buffer. On real
  hardware that copy costs about as much as the dot product. It cannot be kept.

---

## 3. Requirements: how we meet and measure each one

### 3.1 MRD metrics

The MRD targets an ASIC: one A53 at 300 MHz plus accelerators, 45 nm or 28 nm. The board is the
prototype. Each metric therefore has a board measurement and a model that maps it to the ASIC.

| Metric | Target | How we meet it | How we measure it |
| --- | --- | --- | --- |
| Decode speed | >= 0.5 tok/s | Offload all Q8_0 matrix-vector products. Model: `T_token = T_cpu_rest + MACs / R_accel + N_jobs * t_job`. With `T_cpu_rest` about 0.28 s at 300 MHz [E] and 494 M MACs per token [E], any `R_accel` above 0.3 GMAC/s gives more than 0.5 tok/s | **Board in MRD mode** exactly as Lab 1 section 5 prescribes (CPUs 1-3 offline, CPU 0 at 300 MHz), accelerator loaded, `decode_tok_s` from the benchmark harness and from `llama-cli` timings. Report CPU-only and accelerated side by side |
| Accuracy | > 20.0 | Qwen2.5-0.5B-Instruct scores 51.4 CPU-only. The accelerator must not change the score beyond run-to-run noise | Lab 1 `benchmark.py` on the board, accelerated build, public split, seed 42. Compare with the CPU-only build of the same commit |
| Accelerator area | <= 0.5 mm^2 | Streaming datapath with one small local memory (activation vector). No weight storage on chip. One block-wide MAC array, one FP scale-and-accumulate unit | Design Compiler on the HLS-generated RTL with FreePDK45 (Nangate cells); memories estimated separately (section 9.3). Report 45 nm, and 28 nm by scaling |
| Accelerator power | < 100 mW additional | Small datapath; clock chosen by the timing estimate | DC `report_power` with switching activity from an RTL simulation of a real GEMV job, plus memory power. Cross-check with Vivado `report_power` for the accelerator hierarchy, and optionally with the board's PMBus rail sensors |
| Platform | one A53 at 300 MHz | Our own claims of MRD compliance always use MRD mode on the board | The run log records `nproc`, `scaling_cur_freq` and the PL clock |

The FPGA configuration we submit for the leaderboard and the ASIC configuration we cost must be the
same RTL. If the MAC width or port count is a parameter, the area and power numbers are reported for
the submitted parameter values.

### 3.2 Submission requirements

| Requirement | How we meet it | How we check it |
| --- | --- | --- |
| Modified llama.cpp repository with HLS/RTL, Vivado files, `.bit`, `.hwh` | All hardware lives under a new top-level `soc/` directory (section 7.1). The bitstream and hwh are committed at a fixed path | A clean clone builds `llama-server` with the documented command; a script checks that every path named in `submission.json` exists |
| Top-level `submission.json` | Schema version 1 has two parts: `bitstream` (repo-relative `bitstream_path` and `hwh_path`, each with a SHA-256; the two files must share a basename) and `model` (a download `url` and its SHA-256). Generate it with `scripts/make_submission.py --bit soc/overlay/llama_accel.bit --model-url <url>`; rerun with no arguments after every bitstream rebuild to refresh the hashes | The script itself refuses missing files and mismatched basenames. A repo check fails if the committed hashes do not match the committed files. The placeholder `submission.json` now in the tree is not valid JSON (trailing comma) and gets overwritten by the generator |
| Model is fetched by URL and hash | The schema only requires a direct `https://` URL whose last path segment ends in `.gguf`, plus the SHA-256 of the downloaded file. The file must be downloadable without login, so it cannot sit in this private repo. It does **not** have to be an upstream file: a GGUF we produce ourselves and host in a public Hugging Face repo is valid. Iteration 1 uses the official Qwen file. A self-hosted GGUF is an option from G2 on (section 4.1) | URL matches the schema pattern; an anonymous download from a clean machine gives the hash in `submission.json` |
| No setup script: the grader loads the bitstream and runs the benchmark | Everything else the accelerator needs (register mapping, pinned memory) is done by `llama-server` itself at start. No boot change on the graded path. Since 2026-11-13 a kernel module and a device tree overlay are allowed, through the optional `kernel` block in `submission.json` (section 13) | A cold-start test on the board: load the bitstream, start `llama-server` with nothing else prepared, run the benchmark |
| Must build and serve `llama-server` | The Lab 3 HAL only built `llama-cli`. The in-tree HAL sits in `ggml-cpu`, so every tool gets it, including `llama-server` | Benchmark harness run on the board |
| All benchmarks finish within 1 hour (raised from 30 minutes; download and build not counted); 60 s per item; 300 s boot | Budget in section 9.1. Model load, weight repacking and bitstream load must fit in the boot timeout. Any accelerator fault falls back to the CPU instead of hanging | Timed full benchmark runs; a fault-injection test (accelerator absent) must still finish |
| Graded from `main` of the Classroom 50 repo | Development happens on `dev` here. Merging a reviewed pull request from `dev` into `master` is a submission: the `Submit` workflow validates `submission.json` and pushes the commit to Classroom 50 `main` (rules in `AGENTS.md`). First submission as early as a valid bitstream exists | The `Submit` run is green, the commit is on Classroom 50 `main`, and a score appears on the daily table |
| Slides on Canvas, peer report | Milestone M6 (Dec 10) | n/a |

**What we know about the grader:** it reads `submission.json`, downloads the model, loads our
bitstream on a real board with the permissions that needs, and runs the Lab 1 benchmark. No setup
script runs. The leaderboard is a **Pareto front with speed on one axis and accuracy on the other**,
and the model choice is free.

**Still inferred [E]:** the grader cannot be running in MRD mode. At 0.5 tok/s the ten IFEval items
alone (up to 256 tokens each) would take 85 minutes and each would hit the 60 s item timeout. So the
leaderboard run is almost certainly at full board speed with all cores, which is where the CPU is
hardest to beat. Two details remain open and are answered by the first push (section 13): whether
the grader builds `llama-server` from our source or runs a binary we commit, and whether our process
runs as root. Until then we keep both a clean source build and a committed static binary.

---

## 4. Model choice and profiling

### 4.1 Model and quantization

**Recommendation: Qwen2.5-0.5B-Instruct Q8_0 for bring-up and as the fallback submission.
Evaluate Q4_0 of the same model as the first optimization, and adopt it if the measured score
stays within about 3 points of Q8_0.**

| Option | For | Against |
| --- | --- | --- |
| **Qwen2.5-0.5B Q8_0** (recommended start) | 51.4 score, 2.5x the target. Chat template, non-reasoning. Kernel, golden model and testbenches exist. Simplest hardware (int8 x int8, one FP16 scale per 32) | 676 MB. One byte of DDR traffic per MAC, so speed is capped by memory bandwidth |
| Qwen2.5-0.5B Q4_0 (evaluate at gate G2) | Same simple block layout (32 weights, one FP16 scale) at 4 bits, about half the DDR traffic per token, so up to about 1.9x the bandwidth-limited speed [E]. Smaller multipliers | Accuracy not yet measured by us. Needs a second kernel variant and a check of how `GGML_CPU_REPACK` treats Q4_0 at load |
| Q3_K_M / Q2_K | Scores 48.5 and 48.1 [M], so the model tolerates low precision | K-quant super-blocks with packed 6-bit scales are much harder to decode in hardware. On the CPU they were no faster (5.95, 5.57 tok/s). Not worth the hardware cost |
| Smaller models (LFM2.5-230M, Supra2-100M) | Fewer MACs per token | No scores reported in Lab 1. LFM2 has conv1d layers that would stay on the CPU. Unknown accuracy risk for a ranking we cannot see yet |

Tradeoff accepted: Q8_0 first means the first accelerated numbers may not beat the four-core CPU.
That is acceptable because the first goal is a working pipeline, and Q4_0 reuses almost all of it.

**The leaderboard is a Pareto front, so one submission is one point and the aim is not to be
dominated.** Other teams most likely start from the same Qwen2.5-0.5B Q8_0 point (about 51 score,
about 5.4 tok/s). A faster point at the same accuracy is on the front. A Q4_0 point that gives up a
few accuracy points for a large speed gain is also on the front, unless another team has both. A
larger model made usable by the accelerator (for example Qwen2.5-1.5B at 4 bits) would be a
high-accuracy point; it is an option at G2 only if the accelerator leaves speed to spend. We pick
the final point from the published daily scores, not in advance.

**A self-hosted GGUF is allowed** (section 3.2), which opens choices the official files do not
offer: our own quantization mix (for example 4-bit for the large FFN and output matrices, 8-bit for
the small attention matrices), quantized from the F16 original instead of from Q8_0, with tensor
alignment chosen for the accelerator. It does not remove the load-time copy, because weights must
still be moved into pinned memory, and repacking during that copy is free. Recommendation: use the
official file until G2, and build our own only if the G2 data shows a mix that moves our Pareto
point. Tradeoff: one more artifact to produce, host and keep in sync with the hash.

The 50-item quality suite is small, so a few points of difference between runs is noise.
Model decisions use at least the full 50 items and, where time allows, a second seed.

### 4.2 What dominates the runtime

Lab 1's gprof run was single-threaded at 300 MHz, which is the MRD configuration, so it is the
right profile for the MRD argument: about 89% of time in the Q8_0 dot product, all of it called from
`mul_mat`. Nothing else exceeds 1.4%. Re-measured in #3 on this revision (one thread, MRD, gprof): **92.3%** for Qwen2.5-0.5B and 91.9% for MNN-Pocket-0.3B
([soc/model/profile.md](../soc/model/profile.md)).

Estimated work per decoded token for Qwen2.5-0.5B (hidden 896, FFN 4864, 24 layers, vocabulary
151,936) [E, from the published architecture; verify with a GGUF dump]:

| Part | MACs per token | Share |
| --- | ---: | ---: |
| 24 layers: Q, K, V, O, FFN gate / up / down | about 358 M | 72% |
| Output projection (vocabulary x 896) | about 136 M | 28% |
| Total | about 494 M | |

That is about 170 matrix-vector products per token. Even 100 us of fixed overhead per job costs
17 ms per token, so per-job overhead matters at full speed (185 ms per token today) and is
irrelevant in MRD mode.

Profiling still owed (first tasks in the loop):

1. Re-profile on **this** llama.cpp revision. Upstream changed `ggml-cpu` heavily since d25aae84
   (new tiled matmul path, `sgemm` changes, `vec.cpp`). Confirm the Q8_0 path and the 89% share.
2. Per-operation timing with four threads at 1.2 GHz. gprof at one thread does not show where
   the multi-threaded run spends time.
3. Split prefill (prompt processing) from decode. Forty of the fifty benchmark items are
   prompt-only (one token with log-probabilities), so prefill decides whether items time out.

Done in #3 for MNN-Pocket-0.3B Q8_0 (chosen for profiling in `soc/model/baseline.md`) and compared with
Qwen2.5-0.5B; details in [soc/model/profile.md](../soc/model/profile.md).

- The Q8_0 path is the plain `vec_dot` loop: the tiled path is x86-only and `sgemm` and weight repacking need
  `dotprod` or `i8mm`, which the A53 lacks. All 197 matrix products per token reach `ggml_compute_forward_mul_mat`.
- The GGUF dump confirms 493,961,216 MACs per token for Qwen2.5-0.5B Q8_0 (output projection 136,134,656, 27.6%), so the
  494 M estimate stands. MNN-Pocket-0.3B needs 302,776,320 MACs per token, 19.4% in the output projection.
- Per-op timers at four threads: `MUL_MAT` is 94 to 96% of decode, with a matmul rate of about 3.0 GMAC/s (0.20 GMAC/s in MRD) for
  both models. The non-matmul ops cost 6 to 7 ms per token at full speed and about 40 ms in MRD for both, against the 0.28 s [E]
  above, so `T_cpu_rest` is about 7 times smaller than estimated. CPU-only MRD decode is 0.40 tok/s for Qwen2.5-0.5B and 0.64 for
  MNN-Pocket-0.3B.
- Prefill costs 71 ms per token against 107 ms for decode at full speed. At the MRD prefill rate (0.82 tok/s), 38 of the
  50 benchmark prompts need more than 60 s of prefill alone, so the default item timeout would fail most items in a
  CPU-only MRD run. This is a projection from rates, not a measured run.

### 4.3 Should we go beyond the Q8_0 dot product?

**Recommendation: yes on the boundary, not yet on the set of kernels.**

- **Change the boundary now:** accelerate the whole Q8_0 GEMV (all rows of one weight matrix against
  one activation vector) as a single job. Same arithmetic as Labs 2 and 3. This is where the 89% is.
- **Do not add other kernels until a profile of the accelerated system says so.** With 89% offloaded,
  Amdahl caps the gain near 9x, and the remaining 11% is spread thin. After the first accelerated
  run, re-profile and take the top item. Likely candidates, in the order we expect [E]: activation
  quantization (`quantize_row_q8_0`), the attention dot products over the F16 KV cache
  (`flash_attn_ext`, `vec_dot_f16`), `swiglu`, RMS norm.
- **A second weight format (Q4_0) is the most valuable "beyond Q8_0" item**, because it attacks the
  bandwidth limit instead of the last 11%.
- **Multi-column prefill** (several activation vectors per pass over the weights) is the second
  candidate. It multiplies prefill speed without more DDR traffic. Take it only if prefill is what
  limits the benchmark.

---

## 5. HW/SW partitioning and accelerator architecture

### 5.1 Partition

| On the accelerator | On the ARM |
| --- | --- |
| Q8_0 GEMV: per-block integer dot, FP16 scale decode, FP32 scale and accumulate, per-row result | Tokenizer, chat template, HTTP server, sampling |
| Fetching weights from DDR (AXI master) | Activation quantization to Q8_0 (cheap; candidate to move later) |
| Writing results to DDR | Attention, norms, activations, residual adds, KV cache |
| | Model load, one-time weight repacking, job submission |

### 5.2 Reuse and change

| From | Reuse | Change |
| --- | --- | --- |
| Lab 2 part 3 | Scalar golden reference `quants_modified.c` and its testbench style | Extend to a GEMV golden model (rows x columns) |
| Lab 2 part 6 V3 | Arithmetic, including the subnormal FP16 handling; split value / scale interface; test vectors | Widen from 4 elements per cycle to one 32-element block per cycle. Replace the 128-entry partial-sum array with a few interleaved accumulators. Replace BRAM array inputs with a weight stream. Make the MAC width a parameter |
| Lab 3 accelerator model | Register map conventions (CTRL / STATUS / ERROR / N, sticky DONE, IRQ enable), activation reuse across rows, error codes, the lesson that request count dominates | No per-row jobs, no 8-row limit, no local weight banks. One job is a whole matrix |
| Lab 3 driver | Probe, `mmap` and error paths; interrupt handling pattern | The base for `soc_accel.ko`, which only allocates the buffers and maps the registers: no per-job system call and no interrupt (section 5.4) |
| Lab 3 HAL | Eligibility checks, validation mode (compare against the CPU kernel), counters | Hook moves to `mul_mat`. Fallback instead of abort. No `llama-arg.patch` |
| Lab 3 virtual platform | Cited as prior co-verification; its test suites remain the reference for protocol tests | Not extended (section 8) |

### 5.3 Accelerator datapath

The contract between hardware and software is [`soc/docs/INTERFACE.md`](../soc/docs/INTERFACE.md) and
[`soc/golden/soc_accel_regs.h`](../soc/golden/soc_accel_regs.h) (#9). They are authoritative; this section
only summarises them, and where the two disagree the spec wins.

```
 DDR (weight records)           local memory                DDR (I/O buffer)
        |                  up to max_vecs activation records      ^
   AXI master read (v1 HP0; v2 HP1 direct)     |                  |
        v                                      v                  |
   reader --> scale decode --> 16x int8 MAC per beat --> NACC accumulators --> combine --> AXI master write
        ^
   registers (AXI-Lite on HPM0, generated by Vitis HLS): AP_CTRL, ROWS, COLS, VECS, W_ADDR, ACT_ADDR,
   RES_ADDR, FLAGS, return code; HW_VERSION and HW_CAPS (max_vecs, log2(NACC), max_blocks, XLATE)
```

- **Registers** are the ones Vitis HLS generates for the top-level signature (spec section 2). `ap_done`
  clears on read, so software polls completion from `ap_idle`. Argument registers are not locked during a
  job. No interrupt is used, and there is no hardware cycle counter: software times jobs with `CNTVCT_EL0`.
- **One job** reads up to `max_vecs` activation vectors (`VECS`, provisionally 8, about 43.5 KB) into local
  memory, then streams every weight row once for all of them. Prefill is most of the benchmark (#66), so the
  weights are read once per job, not once per prompt token. `MAX_COLS` is 5,120. A job fits the 2 MB I/O
  buffer and its timeout is at most 2 s (spec section 4.2), so the HAL lowers `vecs` or splits rows for
  the output matrix.
- **Weight layout:** one record per row, the FP16 scales first and padded to 16 bytes, then the int8 values
  (spec section 3.1). Model M is 309 MiB in this layout.
- **Throughput target:** one block (32 MACs) per cycle, 3.2 GMAC/s at 100 MHz, already at or above what one
  HP port can deliver. v1 (#12) does one block per two cycles. Width beyond 32 only pays with a second read
  port.
- **v2 (#75, `soc/hls/gemv_v2/`), measured on the board [M]:** the same core at 250 MHz, its master wired
  straight to HP1 (no SmartConnect, `build.tcl` `SOC_MASTER_PORTS=1 SOC_DIRECT_HP=1`), with coalesced
  result writes (64 beats of each vector collected on chip, then one burst per vector). v1's writer
  sends one single-beat write per beat, scattered across the vectors' arrays when `vecs` > 1; at 187.5 MHz
  and above those writes, not the reads, set the speed. v2 reads **3.81 GB/s** with one vector (99% of the
  3.84 GB/s DDR ceiling, #16) and 95 to 98% of that with 2 to 8; model M's output matrix takes 16.5 ms
  against v1's 26.7 ms at 150 MHz (1.62x), 17.2 against 29.2 ms with 7 vectors (1.70x). 22,515 LUTs,
  239 DSPs, WNS +0.190 ns for the committed bitstream (an earlier build of the same design gave +0.090 ns): little timing margin. The results keep the per-vector layout: an interleaved
  layout was 0.1 to 1% faster in hardware but costs the HAL more to reorder than it saves (#75 step 3),
  so the interface is unchanged. Job times of every variant: `soc/model/gemv_v2_jobs.csv`.
- **v3 A16Q4 (#81, `soc/hls/gemv_v3/A16Q4/` and `engine/`), measured [M, 2026-11-19]:** Q4_0 x A16, exact
  fixed point, purpose-built limits (768 columns, 4,096 rows, 1 vector), with the whole-model engine in the
  same IP. Committed bitstream `llama_accel_v3_A16Q4` from `f8491a311`, 250 MHz, master straight on HP1:
  **35,765 LUTs (50.7%), 27,801 registers, 129 DSPs (35.8%), 52.5 BRAM tiles (24.3%)**, WNS +0.003 ns (little
  margin), WHS +0.010 ns (`logs/llama_accel_v3_A16Q4_utilization.rpt`). The GEMV core alone (out-of-context
  place and route, 250 MHz): 10,263 LUTs, 32 DSPs, 9.5 BRAM tiles, WNS +0.340 ns. **DSPs freed against v2's
  239: 207 for the core alone, 110 for the whole design with the engine**; it fits the ZU3EG's 360 DSPs with
  231 to spare. On the board: Q4_0 weights at 3.78 GB/s on large matrices (3.31 to 3.64 on accel-lm-5M's,
  per-job start-up); a token through the engine takes 852 us + about 1.0 us x position, about 1,150
  tokens/s from the engine alone. The ASIC area estimate is #34's, for the design chosen.
- **v3 A16Q8 (#81, `soc/hls/gemv_v3/A16Q8/`, the same engine), measured [M, 2026-11-19]:** Q8_0 x A16, exact
  fixed point; A16, not A8, since its 16 int8 x int16 products a cycle are 16 DSPs. Committed bitstream
  `llama_accel_v3_A16Q8` from `2f5c47fee`, 250 MHz on HP1: **34,591 LUTs (49.0%), 26,881 registers, 143 DSPs
  (39.7%), 52.5 BRAM tiles (24.3%)**, WNS +0.026 ns, WHS +0.017 ns. **96 DSPs freed against v2's 239**; it
  fits the ZU3EG's 360 with 217 to spare. On the board: 3.79 GB/s on 4,096 x 768; a token through the engine
  with accel-lm-5M Q8_0 takes 1,396 us + 1.0 us x position, about 690 tokens/s (A16Q4 with the QAT Q4_0
  model: 852 us, about 1,150).
- **v4 A16Q4 (#125, `soc/hls/gemv_v4/A16Q4/` and `engine/`), measured [M, 2026-12-01]:** v3's A16Q4 core with a
  v4 engine that overlaps the weight stream with the element work: a weight reader on a second AXI master
  (`m_axi_gmemw`, HP1; the rest on HP0) fills a FIFO ahead of the GEMVs (4,096 beats; 1,024 since #128), and each GEMV's results go
  straight into the next step (q/k/v, residual adds with RMSNorm's sum of squares, V's block maxima, SwiGLU).
  `-DSOC_GEMV_KV8=1` builds the KV cache in A8 (`HW_CAPS.KV8`, INTERFACE.md 11.7). With gen-L2nm-ow8 in MRD mode
  (`benchmark.py`, mean of 3): **1,331.0 tok/s** (A16; 54,527 LUTs, 128 DSPs, WNS +0.025 ns after re-placement)
  and **1,377.9 tok/s** (A8 KV; 55,891 LUTs, 192 DSPs, WNS +0.003 ns, `soc/overlay/llama_accel_v4_A16Q4_kv8`),
  against v3's 1,220.73; a token takes 564.7 (A16) or 563.3 (A8 KV) us + 0.729 or 0.397 us x position, bit exact.
  `submission.json` points at the A8 KV build with a 1,024-beat weight FIFO (iteration 9, #128:
  `soc/overlay/llama_accel_v4_A16Q4_kv8_wq1024`, **graded 1,368.44 tok/s, score 32.9**, 571.6 + 0.393 us x position; iteration 10 keeps it with PR #132's HAL, graded 1,362.00 tok/s, score 32.9, and re-graded unchanged as iteration 11 at 1,455.21 tok/s; iteration 12 runs the one-layer gen-L1nm-ow8 on it, graded 1,832.10 tok/s, score 23.0), the depth at which
  the ASIC estimate fits 0.5 mm² (0.480 mm² at 28 nm, 50.9 mW). Details in `soc/hls/gemv_v4/engine/README.md`.
- **Results** are FP32 per row, one array per vector. Summation uses a fixed order with
  `SOC_ACCEL_NACC` = 8 accumulators, so hardware is **bit-exact against the golden model** (#10). Against
  ggml's CPU path it matches within the bound of spec section 8, `2 x (nb + 6) x 2^-24 x S`.
- **Errors and timeouts:** return codes 1 to 6, the per-job timeout (`soc_accel_timeout_ns()`) and the 2 s
  start-up wait are in spec section 7.

### 5.4 ARM-FPGA communication

The tutorial's structure is kept: an HLS IP with an AXI-Lite slave on `M_AXI_HPM0_FPD` at
`0xA0000000`, an AXI master to `S_AXI_HP0_FPD` (`S_AXI_HP1_FPD` later, #24), and PL clock 0 from the
PS at `SOC_PL_MHZ` (section 9.1). #16 measured that HP1 alone reaches the DDR ceiling (3.84 GB/s at
250 MHz and above) while HP0 stops at 3.56 to 3.71 GB/s, and that a second port adds nothing once one
port runs at 250 MHz. Below 250 MHz the two ports are within 1.3% (equal at 150 MHz), so the GEMV's
master is worth moving to HP1 once the port runs at 250 MHz or above; #75 tracks that move and the
`build.tcl` option it needs. A faster PL clock is worth more than a second port (section 9.1). Why HP0
is slower near the ceiling (perhaps the DisplayPort controller sharing its DDR port) is not confirmed. Since 2026-11-13 the grader can load a kernel module and a device
tree overlay with the bitstream (section 13). So a small driver of ours, `soc_accel.ko` (#64), owns the
device's memory: it gives `llama-server` physically contiguous buffers from CMA, as many as the
weights need, and maps the registers. Everything else (building jobs, polling, fallback) stays in the HAL, in user space.

**On the graded path:**

1. The grader loads `llama_accel.bit` and its `.hwh` with PYNQ, which sets the PL clocks and the
   AXI port widths from the `.hwh` (`soc/sw/BRINGUP.md` section 3; `ps_check.py` verifies this on
   our board, #8).
2. It `insmod`s `soc_accel.ko` and applies `soc_accel.dtbo`, both named in `submission.json`'s
   `kernel` block. The overlay adds one node, compatible `team2,soc-accel`, with the register window
   (`0xA0000000`, 64 KiB). The probe records the window and creates `/dev/soc_accel`. The grader
   loads the bitstream before these two steps (confirmed 2026-11-13), but the probe still touches
   no hardware, so it is also safe on a board where no bitstream is loaded.
3. At start, the HAL opens `/dev/soc_accel` and places the weights in buffers (about 309 MiB in the
   accelerator's record layout for model M, about 500 MiB for Qwen2.5-0.5B; the 0.7 GB figure used in tests is Qwen's
   whole GGUF file, a generous upper bound): it
   asks for 128 MB buffers and halves the size whenever one fails, down to 4 MB, until all the
   weights fit. The driver allocates each from CMA and returns its physical address and `mmap`
   offset. A weight matrix that does not fit in one buffer is split by rows across buffers: GEMV
   rows are independent, so each piece is its own job with its own weight address and its own slice
   of the output. The HAL copies and repacks the weights into the buffers once.
4. Each GEMV: the HAL writes the job registers and polls the status register.
5. When `llama-server` exits, closing the device frees every buffer, except while the IP is still
   busy: if the process mapped the registers, the driver reads `AP_CTRL` first and keeps the buffers
   until the IP is idle (soc/sw/BRINGUP.md section 4.2). Nothing stays reserved for the next run,
   and no system setting is changed.
6. The grader then removes the module (confirmed 2026-11-13). Its remove path frees anything still
   allocated (waiting up to 2 s for a busy IP) and deletes `/dev/soc_accel`, so the next team's run
   starts clean.

| Decision | Recommendation | Tradeoff |
| --- | --- | --- |
| Where weights live | **Copy all eligible weight tensors once at model load into the pinned buffers, in an accelerator-friendly layout** (row-aligned, scales separated from values). The accelerator reads them by physical address | Costs load time (about 309 MiB for model M or 500 MiB for Qwen2.5-0.5B, copied once; 700 MiB took 0.6 s on the board [M 2026-11-14]) and memory (the GGUF stays in page cache, which the kernel can evict). In return the hot path has no copies, and the hardware needs no 34-byte block parser |
| Pinned memory | **Several contiguous buffers from CMA, allocated by `soc_accel.ko`** (`dma_alloc_attrs` on the overlay's device, up to 128 per open, at most 256 MB each), freed when the device is closed. The 0.7 GB of weights is **not one contiguous block**: the HAL asks for 128 MB buffers, halves the size on failure, and splits a matrix by rows when it spans buffers. Each job carries its own weight address, so the accelerator needs no chunk table | Both boards have 1 GB of CMA, but it fragments: drivers' allocations that cannot be moved stay scattered through it. A single 700 MB buffer allocated on a freshly booted board (0.27 s idle, 1.23 s with `llama-server` running at `CmaFree` 227 MB [M 2026-11-13]), but not later. After about five hours of uptime on our board, 700 MB no longer allocated in one piece (the largest clean stretch was 391 MB; about 10 MB of immovable driver pages split the region), although 929 MB was free [M 2026-11-14, #64]. The grader runs every team's jobs and loads a bitstream for each, so its region is likely fragmented too. Several buffers need only gaps of a few MB, so placement fails only if free CMA itself runs out. Sizes in Q8_0, scales included (1.0625 bytes per weight; #3's tensor tables): the largest matrix is the output projection, **about 60 MiB for model M** (896 x 65,536) and about 138 MiB for Qwen2.5-0.5B (896 x 151,936); every layer matrix is under 2.5 MB for M and under 4.7 MB for Qwen. So model M needs about 309 MiB in all as records (INTERFACE.md 3.1; size buffers with `SOC_ACCEL_RECORD_BYTES`, not ggml's 307 MiB) and **no matrix is ever split**: whole matrices pack into 128 MB buffers. Qwen's output projection is the one matrix over 128 MB: the HAL tries one buffer of up to 256 MB for it first and splits it by rows only if that fails, at a cost of one extra job per token. Allocating reclaims some file cache. The buffer takes CMA that movable memory would otherwise borrow; the remaining RAM, about 1.2 GB including the rest of CMA, holds the kernel, `llama-server`, the tensors that stay on the CPU and the KV cache [E, measure at G1]. The module must match the kernel exactly; the grader runs the same Ultra96-PYNQ v3.0.1 image and kernel as our board (`5.15.19-xilinx-v2022.1`, confirmed 2026-11-13), so we build against ours, the way `soc/sw/build_fpga_drv.sh` builds the tutorial's (#6) |
| CPU caching of the buffers | **v1: coherent (uncached for the CPU) for everything** | The hot path is unaffected: the CPU never reads the weights, and the activation and result buffers are a few KB per job, with no cache maintenance to get wrong. The one-time 0.7 GB copy into uncached memory is slower [E]; the grader allows 300 s to start and our CPU-only server took 41.6 s. If the copy is too slow: a cached weight region with one cache clean after the copy, or the coherent HPC ports |
| Control | **Registers through the driver's `mmap`** of the overlay's register window | One device node for memory and registers; `/dev/mem` is no longer needed. The driver must not hold the register region exclusively (see the next row) |
| PYNQ's existing PL node | Leave it alone: our overlay adds its own node with its own compatible string | PYNQ's base device tree already has `a0000000.fabric` (generic UIO) at the same address, holding Linux IRQ 53 (BRINGUP.md section 2.4). Our driver requests no interrupt and maps the window without claiming it exclusively, so both can coexist. To verify on the board at the first driver test; the fallback is an overlay fragment that disables the `fabric` node |
| Completion | **Poll the status register** in the submitting thread, for DMA and compute alike | Burns one core while waiting, which in MRD mode has nothing else to do; the course confirmed polling is acceptable. An interrupt is now possible, but it costs a system call and interrupt latency per job, and IRQ 53 is already held by the UIO node. Revisit only if the profile shows polling costs anything |
| Threads | Thread 0 submits the whole GEMV; other threads skip the op | Simple and correct. A hybrid split (the CPU takes some rows with ggml's NEON kernel) would compete for the same DDR bandwidth; leave it as a late experiment. The grader runs one thread, but that thread could still compute CPU rows between starting a job and polling for it, where it now only waits. The gain is bounded by the CPU's 0.20 GMAC/s in MRD (#66) against the accelerator's rate, roughly 1.6 to 3 GMAC/s [E], so about 7 to 12% at best, minus the DDR contention: measure before building it (section 6, item 6) |
| Failure | `/dev/soc_accel` missing, the allocation failing, or a job error or timeout: log once, run on the CPU (whole model at start, the one op at run time) | Lab 3 aborted on failure, which is right for a lab and wrong for an unattended grader. A strict mode (`SOC_ACCEL_STRICT=1`) restores abort for tests, and counters printed at exit show whether any fallback happened. Losing the accelerator costs the score, since CPU-only cannot finish in the hour (below), so the start-up log must make the cause visible |
| Fallback for the memory | **Huge pages plus `/proc/self/pagemap`** (#11, #48), kept as a contingency | Only if the driver path fails on the grader. With row-split jobs, 2 MB pages work like small buffers (one job per piece), so no chunk table is needed, but each job then covers few rows; and writing `nr_hugepages` is a system setting whose acceptability the staff have not confirmed. Huge pages can also be taken from inside the CMA region (#48), so a process must not use both |

**What the grader provides (our `soc_diag.txt`, shared by the staff 2026-11-13):** `llama-server`
runs as `root`; `/dev/mem` and `/proc/self/pagemap` open; `nr_hugepages` is writable; CMA is 1 GB;
`MemAvailable` is 1.6 GB of 2 GB. So both the driver path and the fallback have what they need.

**Still open, each with an owner:**

- ~~The grader's kernel release.~~ Resolved 2026-11-13: the same Ultra96-PYNQ v3.0.1 image and kernel
  as our board, `5.15.19-xilinx-v2022.1` (FINAL_PROJECT_CONTEXT.md).
- ~~The load order, and whether the module is removed after each run.~~ Resolved 2026-11-13: the
  bitstream first, then `insmod` and the overlay; the module is removed after the run. Every graded
  run is one load and unload cycle, so repeated cycles must leave nothing behind (#64 tests three).
- ~~Whether our node and PYNQ's `fabric` UIO node coexist.~~ Resolved by #64's board tests: the
  `fabric` node stays on `uio_pdrv_genirq` and reads the same registers as our driver.
- ~~The uncached copy time against the 300 s start limit.~~ Resolved by #64's board tests: 700 MiB
  in about 0.5 to 0.6 s (1.2 to 1.36 GB/s), so the one-time weight copy is far inside the limit.

**Reading results back is slow** (#75 step 3, `soc/model/rescopy.csv`) [M]. The CPU reads the
non-cacheable I/O buffer at about 58 MB/s in MRD mode, so copying model M's decode output takes 4.2 ms
against 16.5 ms of v2 GEMV time, and prefill results take longer to read than to compute. The same copy
from cache is about 13x faster. #77 follows the HAL (#19): a cacheable I/O buffer, with `DC CIVAC` over
the result area before each job and after it (allowed at EL0, so still no system call per job). The
first optimization pass ships v2 together with that HAL.

**The CPU-only run timed out** (FINAL_PROJECT_CONTEXT.md): 22 of 50 items in an hour, 160 s per
item. So the accelerator is not only for the speed score: without at least 2.25x the CPU-only speed,
no submission finishes and none gets a score.

---

## 6. Porting the HAL onto this llama.cpp

**Recommendation: yes, the HAL goes straight into `ggml/src/ggml-cpu/`. Do not repair the overlay.**

Why the hash check fails: `../Lab3/part4/vec_dot_hal/CMakeLists.txt` replaces upstream `ggml-cpu.c`
with a full local copy pinned to d25aae84 by SHA-256. Upstream has since changed that file
(152 lines) and most of `ggml-cpu/` (39 files, including a new tiled matmul path that runs before
the code the overlay patched). The check is doing its job. Refreshing a 133 KB copied file on every
upstream change is the wrong mechanism for a repo that is itself the deliverable.

What the overlay actually changed is small (verified by diffing it against d25aae84): an include,
the Q8_0 `vec_dot` table entry and `nrows`, a batching loop in `mul_mat_one_chunk`, and two guards
that keep Q8_0 away from `llamafile_sgemm`. With the boundary at GEMV, none of those carry over.

Plan:

1. New directory `ggml/src/ggml-cpu/soc-accel/`:
   - `soc_accel.h`: the one entry point, `bool ggml_soc_accel_mul_mat(params, dst)`, plus init and stats.
   - `soc_accel.c`: eligibility (Q8_0 weights, F32 activation, supported sizes), job build from the
     Q8_0 activation that ggml has already quantized into `params->wdata`, result copy, fallback,
     counters, validation mode. It does not quantize the activation.
   - `soc_accel_arena.c`: the weight buffers from `/dev/soc_accel` (several CMA buffers, 128 MB
     first, halving on failure; section 5.4), weight repacking, splitting a matrix by rows across
     buffers, and the map from each tensor to its pieces (buffer, offset, rows).
   - `soc_accel_dev.c`: register access through the driver's `mmap`, and polling. A second backend, `soc_accel_model.c`, runs
     the C golden model in software so the whole HAL path runs on the x86 host and in tests.
2. One hook inside `ggml_compute_forward_mul_mat` in `ggml-cpu.c`, **right after the barrier that follows
   the activation quantization (line 1396 today) and before the second `llamafile_sgemm` try and the
   chunk loop**: `if (src0->type == GGML_TYPE_Q8_0 && ggml_soc_accel_mul_mat(params, dst)) return;`
   inside `#ifdef GGML_SOC_ACCEL`. At that point `src0` is the Q8_0 weight matrix, `params->wdata`
   holds the activation columns already quantized to Q8_0 by ggml, and all threads are synchronized.
   Profiling (#66, `soc/model/profile.md`) shows every Q8_0 weight matmul on the Cortex-A53 reaches it
   (197 of 197 for MNN-Pocket-0.3B, 169 of 169 for Qwen2.5-0.5B). The hook takes multi-column matmuls
   (`ne11` > 1, prefill) as well as decode (`ne11` = 1): 40 of the 50 benchmark items generate a single
   token, so graded time is mostly prefill. The interface spec (#42, `soc/docs/INTERFACE.md`) batches
   prefill with its `VECS` register: one job carries up to `max_vecs` activation vectors (provisionally
   8) and the hardware reads each weight row once for all of them, so a matrix takes
   `pieces x ceil(ne11 / max_vecs)` jobs instead of one per prompt token. Every thread arrives at the hook, so one thread issues the
   job and the others wait at the next barrier.
3. CMake option `GGML_SOC_ACCEL`, **default ON**, because the grader builds with our CMake defaults
   and passes no flags (section 13). The HAL finds no device on a host or a board without our
   bitstream and runs on the CPU, so ON is safe everywhere. `-DGGML_SOC_ACCEL=OFF` gives stock
   llama.cpp, our CPU baseline from the same commit.
   - The other defaults matter too. `GGML_LLAMAFILE` (ON in llama.cpp) and `GGML_CPU_REPACK` (ON)
     can take a matmul before the usual `vec_dot` path. For Q8_0 on the Cortex-A53 neither does:
     `sgemm`'s Q8_0 kernel needs `__ARM_FEATURE_DOTPROD`, and repack's Q8_0 layouts need run-time
     dotprod or i8mm, which ARMv8.0 lacks. Our hook sits after the tiled check and after the first
     `sgemm` attempt (before the second), so on the A53 it is reached because both decline Q8_0. On an
     x86 host they would take the matmul first, so host tests of the HAL path must disable them
     (`GGML_CPU_TILED_MM=0`, build with `-DGGML_LLAMAFILE=OFF`; not yet checked). A repacked tensor
     would skip the whole function, so a port check below covers it.
4. Runtime control by environment variable (`SOC_ACCEL=off|on|validate`), not new CLI flags, because
   the harness launches `llama-server` itself.
5. Leave `../Lab3/part4/vec_dot_hal` untouched. It is a submitted lab pinned to d25aae84, which is
   still in history if anyone needs to rebuild it.
6. **NEON on the CPU side** (raised by vinle0 in the review of #43). The CPU's own matmul is already
   NEON: on the A53, which has no dot-product extension, ggml's Q8_0 kernel uses `vmull_s8` plus
   `vpaddlq_s16` instead of `vdotq`. #66 measured it at 0.20 GMAC/s in MRD, and the golden model
   (#43) emulates it bit for bit. Rewriting it is unlikely to pay. NEON matters in the CPU work the
   HAL adds, so for the HAL owner to explore and time with the per-op timers (#2):
   - **Per-job activation repack** (on the hot path): ggml's quantized activation in `wdata`
     (34-byte blocks) into the accelerator's record layout (scales first, padded to 16 bytes), a few
     KB per vector, for every job and every prompt token in prefill. Write it as a NEON loop or
     wide copies, so it stays negligible next to the job.
   - **Result scatter**: `res[v][r]` into the `dst` rows after every job, FP32 and mostly
     contiguous, so a vectorized copy.
   - **The one-time weight repack** into the uncached CMA buffers at load (about 309 MiB for model
     M): 700 MiB copied in about 0.5 s on the board (#64), so it does not need NEON, but it should
     use wide stores. Narrow writes to uncached memory are much slower.
   - **CPU and accelerator at once** (section 5.4, Threads): a later experiment, not a plan.

Tradeoff: an in-tree hook means a conflict if we later cherry-pick upstream changes to
`ggml_compute_forward_mul_mat`. One guarded line keeps that cost low, but the hook now sits in the middle
of the function, after the quantization block, so a cherry-pick that touches that block or the barrier needs a
recheck. We do not plan to track upstream.

Port checks that become acceptance criteria: the hook is reached for every Q8_0 weight matrix of the
chosen model (neither tiled, `sgemm`, repack nor KleidiAI takes it first; #66 found all 197 for model M
and all 169 for Qwen2.5-0.5B reach `ggml_compute_forward_mul_mat`); both prefill (`ne11` > 1, in
multi-vector jobs) and decode go through it; multi-threaded runs do not deadlock on the op barrier;
`SOC_ACCEL=validate` reports zero out-of-tolerance rows.

---

## 7. Board flow

### 7.1 Repository layout (new)

```
soc/
  hls/        accelerator C++ source, testbenches, run_hls.tcl
  golden/     C golden models (GEMV) and the register header, shared by HLS testbenches and the HAL
  vivado/     build.tcl (block design, synthesis, implementation, bitstream, hwh export), constraints
  overlay/    committed outputs: llama_accel.bit, llama_accel.hwh
  sw/         load script, tutorial-style driver for bring-up, pinned memory helper, BRINGUP.md
  driver/     soc_accel.c (kernel module), soc_accel.dts (overlay source), and the committed
              soc_accel.ko and soc_accel.dtbo that submission.json's kernel block names
  tests/      on-board unit tests, bandwidth test, scripts for MRD mode and full mode
  model/      performance, power and area model (Python), measurement logs as CSV
  asic/       DC scripts and reports
submission.json            names the bitstream, the module and the model the grader runs
ggml/src/ggml-cpu/soc-accel/   the HAL
```

Vivado and HLS run from Tcl, not the GUI, so any of us can rebuild from a clean clone. Tool
projects go under the clone's `soc/work/`, logs under its `logs/` directory, both git-ignored.

### 7.2 Steps

1. **HLS IP** (Vitis HLS 2022.2, `xczu3eg-sbva484-1-e`): `s_axilite` for control and job registers,
   `m_axi` for weight, activation and result access, interrupt output. C simulation, synthesis,
   C/RTL co-simulation, export IP. Record the generated `x<ip>_hw.h` register map.
2. **Vivado block design** (Tcl, following tutorial section 3(a)7): Zynq UltraScale+ MPSoC with the
   Ultra96-V2 board preset, enable `S_AXI_HP0_FPD` at 128 bits, add the IP, connect AXI-Lite to
   `M_AXI_HPM0_FPD`, the master to HP0, the interrupt to `pl_ps_irq0`, validate, wrapper,
   implementation, bitstream. **Record post-route timing and utilization every build** (Lab 2 never
   did). Export `.bit`, `.hwh` and `.xsa`.
3. **Loading on the board.** Recommendation: load at run time with PYNQ (`Overlay`, which is what a
   `.bit` plus `.hwh` pair is for) or `fpga_manager`, no reboot. The tutorial's method (PetaLinux
   device tree, copy `system.dtb` and `system.bit` to `/boot`, reboot) stays as the documented
   fallback. Tradeoff: run-time loading matches what the grader most likely does and never touches
   the shared board's boot files, but PS-side settings that the boot loader normally applies
   (HP port width, PL clock) must be verified after loading; a wrong HP width is a classic silent
   failure. Our `/boot` has no `system.dtb` or `system.bit`, so the tutorial's copy step does not
   apply to this image as written. PetaLinux, if we need it, runs on `yoshi`.
4. **Linux side:** `insmod soc_accel.ko` and apply `soc_accel.dtbo`, as the grader does; then
   `llama-server` opens `/dev/soc_accel`, gets the CMA buffers and the registers, and builds the
   arena. The module is cross-built on LRC for the board's kernel, as `soc/sw/build_fpga_drv.sh`
   does for the tutorial's `fpga_drv.ko` (#6).

### 7.3 Bring-up order

Each step has one new thing in it. Every step that changes the board needs the owner's go-ahead
(bitstream load, `insmod`, huge pages, CPU hot-plug, frequency).

| Step | What | Proves |
| --- | --- | --- |
| B0 | CPU-only `llama-server` from this repo, benchmark at full speed and in MRD mode | Cross-build, harness, baselines |
| B1 | Tutorial `hls_macc` example (`github.com/gerstl/Board_demo`) end to end. Its `fpga_drv.c` has a `NO_DTS` build with a hard-coded base address and interrupt, so it can run against a run-time-loaded bitstream without a new device tree | HLS export, Vivado, bitstream load, driver, interrupt on this board image |
| B2 | DDR reader test IP: AXI master reads N bytes from a physical address and checksums them; software checks the sum and times it | HP port config, physical addresses from the driver's CMA buffers, **measured read bandwidth** (one port, then two) |
| B3 | GEMV accelerator v1 with a standalone test program (no llama.cpp): random and real weight rows against the golden model | Datapath on hardware, register protocol, post-route timing |
| B4 | HAL on the board in `validate` mode with TinyStories, then Qwen2.5-0.5B | Whole path, numerics on real tensors |
| B5 | Benchmark harness with the accelerated `llama-server`, both modes | The deliverable pipeline |
| B6 | Classroom 50 push (CPU-only first, right after B0; accelerated after B5) | Autograder |

---

## 8. Verification

| Level | What runs | Pass criterion |
| --- | --- | --- |
| Golden model | GEMV C model against the Lab 2 part 3 scalar reference and against `ggml_vec_dot_q8_0_q8_0` on dumped real tensors | Relative error within the Lab 2 tolerance; edge cases (zero vectors, max values, subnormal scales) |
| HLS C simulation | Accelerator source against the golden model: all legal sizes used by the model, random data, Lab 2's 7,803 cases adapted | Zero failures |
| C/RTL co-simulation | Subset of the same tests on RTL, with AXI memory models | Zero failures; cycle counts recorded for the performance model |
| Post-implementation | Vivado timing and utilization | WNS >= 0 at the chosen PL clock |
| HAL on host | Software backend: `mul_mat` results against stock ggml for every weight shape in the model; `test-backend-ops` where applicable | Within tolerance; no fallbacks counted |
| On-board unit | Standalone test: register protocol, error paths, DDR reader checksum, GEMV against golden | Zero failures; bandwidth logged |
| On-board integration | `SOC_ACCEL=validate`: every accelerated row also computed on the CPU and compared | Zero out-of-tolerance rows over a full prompt and 64 tokens |
| End to end | Greedy, fixed seed, CPU build against accelerated build (the Lab 3 `validate_lab3.py` method) | Same text for TinyStories and a Qwen prompt, or an explained divergence within tolerance |
| Benchmark | Lab 1 harness, accelerated against CPU-only, same commit | Score within noise of CPU-only; no item errors or timeouts; full run under 1 hour |
| Robustness | Start without bitstream; start twice; kill mid-job | Clean fallback or clean error; the board stays usable |

**Recommendation: do not extend the Lab 3 QEMU/SystemC platform to the new accelerator.** HLS
co-simulation covers the RTL, the software backend covers the HAL, and a bitstream build takes
about an hour. Tradeoff: no full-system simulation before hardware, so integration bugs show up on
the board. The staged bring-up (B2 to B4) is the mitigation. If a design review requires a virtual
prototype of the final architecture, the Lab 3 model is the starting point and this becomes a task.

Reporting rule from our conventions: C simulation, synthesis, co-simulation, implementation,
on-board runs and autograder scores are separate checks. Every result says which ones ran.

---

## 9. Performance, power and area model

### 9.1 Performance

One analytic model, `soc/model/perf_model.py`, with every parameter taken from a logged measurement:

```
T_token = T_cpu_rest(f_cpu, n_cores)                       measured: per-op timing with the accelerator on
        + sum over GEMV jobs of [ t_job_fixed + bytes_weights / B_read + rows * t_row_out ]
B_read  = min(MAC width * f_pl, HP port rate * ports, DDR rate)
```

- Calibrate with B2 (bandwidth), co-simulation cycle counts, and per-op timers in the HAL.
- Measured terms of `B_read` (#16, `soc/model/ddr_bandwidth.csv`) [M]: HP port rate = 16 bytes x
  `f_pl` (1.60, 2.40, 3.00 GB/s at 100, 150, 187.5 MHz); DDR rate 3.84 GB/s (HP1; HP0 3.56 at 250 MHz,
  3.71 at 300 MHz); two ports together 3.20, 3.46, 3.50 GB/s at 100, 150, 187.5 MHz and 3.79 to 3.80
  above, so the `ports` factor is only worth it below 250 MHz. Model M's 309 MiB per token then takes
  135 ms at 2.40 GB/s (today's GEMV, 150 MHz), 108 ms at 3.00 GB/s (187.5 MHz) and 84 ms at 3.84 GB/s.
- Validate by predicting tok/s for a configuration before measuring it. A prediction off by more
  than 20% means the model is missing a term.
- Use it for three things: the MRD claim (300 MHz, one core), choosing the next optimization, and the
  1-hour budget.
- v2's measured terms (#75) [M]: `B_read` = 3.81 GB/s for one vector and 95 to 98% of it for 2 to 8
  (`soc/model/gemv_v2_jobs.csv`), so model M's weights take about 85 ms per token. The result copy is a
  separate CPU term, about 58 MB/s from the non-cacheable buffer today: roughly 20 ms per decode token
  [E], about 1.5 ms once #77 reads through the cache [E].

**Calibration against graded runs (#22) [M].** The predictions recorded before each graded run, against the grader's
result (`soc/model/iterations.csv`):

| Iteration | Predicted, MRD tok/s | Graded tok/s | Error | How predicted |
| --- | ---: | ---: | ---: | --- |
| 2, v1, LFM2.5-350M | ~4 | 4.59 | +15% | G1's per-token split scaled by weight bytes |
| 3, v2 + #77, tiny-lm-8M | 41.1 | 40.08 | -2.5% | board run of the exact files, MRD |
| 4, v2 + #77, LFM2.5-350M | 6.0 to 6.5 | 6.89 | +6 to 15% | iteration 2's measured token, v2's weight rate, #77's copy |
| 5, v2 + #77, tiny-lm-8M fine-tuned | 59.09 | 61.36 | +3.8% | board run of the exact files, MRD |

- **Both methods meet the 20% rule.** The hand model is good enough to rank options. A board run of the exact submitted
  files in MRD mode predicts the grader within a few percent, so it's the check before every push.
- **The hardware alone, iteration 2 to 4 (same model):** 1.50x, at an identical score.
- **For tiny-lm-class models, the GEMV is no longer the main cost.** Weight streaming is ~2 of iteration 5's 16.3 ms per
  token [E]. The rest is per-job overhead and CPU-side ops, which is what #25's profile and #81 Part B measure next.

Benchmark time budget at full speed [E]: IFEval is at most 2,560 generated tokens, about 8 minutes
at 5.4 tok/s. Forty ranking items are prompt-only. Lab 1's CPU-only runs completed, so the budget
holds as long as the accelerated build is not slower than the CPU, which the fallback guarantees in
the worst case. Measured wall time per run goes in the log.

### 9.2 Timing (ASIC)

Synthesize the accelerator RTL with DC at the target clock. The MRD names 300 MHz for the A53, not
for the accelerator, so we report the accelerator's achievable clock and use that clock in the MRD
performance model. On the board, MRD-mode runs use a PL clock no faster than the ASIC estimate supports.

### 9.3 Area

- Logic: DC with the FreePDK45 Nangate library on the HLS-generated Verilog; report cell area and an
  assumed utilization for placed area.
- **Known obstacle:** HLS instantiates Xilinx floating-point cores, which DC cannot synthesize.
  Recommendation: for the ASIC estimate, substitute DesignWare floating-point components
  (`DW_fp_mult`, `DW_fp_add`, `DW_fp_i2flt`) behind the same module interfaces. Tradeoff: the costed
  FP units are not the ones in the bitstream. They compute the same function, and we state it. The
  alternative, hand-written FP or fixed-point scaling in HLS C so one RTL serves both, is cleaner
  but costs verification time; take it only if the schedule allows.
- Memory: the activation buffer as an SRAM estimate (bit count times a published 45 nm bit-cell area
  with a periphery factor), and as flip-flops for an upper bound.
- 28 nm by standard scaling from 45 nm, stated as a scaled estimate.

### 9.4 Power

- DC `report_power` with a SAIF file from RTL simulation of a real GEMV job (weights from the model).
- Add memory power from the same source as the area estimate.
- Cross-checks: Vivado `report_power` for the accelerator hierarchy (an FPGA number, expected to be
  well above the ASIC one), and board rail power with and without the accelerator running if the
  PMBus sensors are readable.
- "Additional system power for accelerators" is read as accelerator logic plus its local memory.
  Bus and DDR activity are reported separately.

---

## 10. Design iteration loop, milestones, risks

### 10.1 The loop

```
profile --> partition --> HLS --> integrate --> measure --> optimize --> repeat
```

Each pass through the loop produces one row in `soc/model/iterations.csv`: commit, model file,
accelerator parameters, LUT/FF/DSP/BRAM, WNS, tok/s at full speed and in MRD mode, score, peak RSS,
and the model's prediction next to the measurement. A change is kept only if it improves a measured
number and passes the verification ladder.

| Stage | Input | Output | Gate to the next stage |
| --- | --- | --- | --- |
| Profile | Current build on the board, both modes | Per-op time breakdown, decode and prefill split | Top item is at least 5% of token time |
| Partition | Profile, performance model | Decision note: what moves, predicted gain | Predicted gain at least 10%, area and power still inside the MRD |
| HLS | Golden model | IP that passes C sim and co-sim, resource report | Zero failures |
| Integrate | IP, HAL | Bitstream with WNS >= 0, HAL passing host tests | On-board unit tests pass |
| Measure | Board | tok/s, score, per-op timers, bandwidth | Validate mode clean |
| Optimize | Measurement against prediction | Next bottleneck named | Loop |

Planned passes:

| Pass | Content | Decision gate at the end |
| --- | --- | --- |
| 0 | CPU-only baseline on this revision, both modes | G0: baselines logged; MRD-mode CPU speed known |
| 1 | GEMV v1: one HP port, Q8_0, polling, correctness first | G1: accelerated end-to-end benchmark run completes |
| 2 | Bandwidth: 32 MACs per cycle, second HP port, PL clock, per-job overhead | G2: **does Q8_0 beat four cores? Decide Q4_0 from measured accuracy and bandwidth** |
| 3 | Q4_0 kernel, or prefill multi-column, or the next profile item, whichever the model ranks first | G3: last feature in; later work is tuning until the Dec 7 freeze |
| 4 | Tuning until the Dec 7 freeze; final measurements and ASIC estimates on the frozen RTL on Dec 8 | Submission |

### 10.2 Milestones, working back from 2026-12-08

Fixed dates: first design iteration by Nov 17, code due Dec 8, presentation Dec 10. The rest are our
own targets. Scores are published once a day, so accelerated builds go to the autograder from M2 on;
the Dec 8 push should be a build the grader has already scored once, with only final numbers added.

| Date | Milestone | Content |
| --- | --- | --- |
| Thu Dec 10 | M6: presentation | Final presentation and slides on Canvas, peer reports |
| Tue Dec 8 | **M5: due** | All final-submission tasks: the ASIC synthesis flow, power and area estimates and the MRD compliance table (#27, #33, #34), final measurements (#37), the last Classroom 50 push (#38), and the final PRD and documentation (#39) |
| Mon Dec 7 | M4: freeze | Last design iteration submitted and verified. Grading takes our best submitted point (the one closest to the Pareto front), so there is no single final design to choose: after this, only measurement, packaging and documentation |
| Sun Nov 29 | M3: final push | v3 (#81), the next hardware iteration: Q4 and Q8 accelerator versions, each with its HAL (#30, #31), plus fused layer ops where #25's profile shows the gain. Custom models at Q4 and Q8 and at several sizes (#26). Keep iterating and submitting; each graded run is a candidate point |
| Mon Nov 23 | M2 | **Done 2026-11-18.** v2 at 250 MHz on HP1 and the cacheable read-back (#75, #76, #77) graded in iterations 3 to 5. 32.4 at 61.36 tok/s is on the Pareto front. G2 (#29): explore both 4-bit and 8-bit with two model lines. ASIC numbers moved to M5 |
| **Tue Nov 17** | **M1: first design iteration** | Passes 0 and 1 complete: accelerated `llama-server` finishes the benchmark on the board in both modes (B0 to B5), with one row in `iterations.csv`. Speed may be below the CPU. PRD draft done |
| Fri Nov 13 | M0: pipeline proven | B0 done and a CPU-only submission pushed to the autograder. Tutorial example running (B1). HAL passes on the host with the software backend. GEMV v1 passes C simulation |

The early end-to-end run is B0 plus the CPU-only autograder push in the first days. It does not wait
for hardware. M1 in one week is tight; the cut line if it slips is B2's two-port measurement and the
huge-page chunk table (v1 may use a smaller CMA buffer with TinyStories-sized or partial offload first),
never the end-to-end run itself.

Three parallel tracks so each of us can work independently from day one (week 1 ends Nov 17):

| Track | Week 1 | Week 2 | Weeks 3 and 4 |
| --- | --- | --- | --- |
| A: software | Baselines and profiling, in-tree HAL with software backend, arena and repacking, HAL on the board, validate mode | Benchmark runs, per-job overhead | Q4_0 software side, final packaging |
| B: hardware | Golden GEMV model, GEMV v1 in HLS, co-sim, first bitstream | Timing closure, 32-wide datapath, second port | Q4_0 kernel or next kernel, freeze |
| C: platform and models | Tutorial bring-up, Tcl flow, DDR reader test, PRD, submission packaging and first autograder push | Overlay loading, on-board tests, performance model | DC area, power and timing, final metrics, slides |

### 10.3 Riskiest items

| # | Risk | Why it matters | Mitigation and early test |
| --- | --- | --- | --- |
| 1 | The accelerator does not beat four NEON cores at full speed | The leaderboard compares speed; Q8_0 traffic is near the DDR limit [E] | B2 measures bandwidth in week 1. Q4_0 and a second HP port are the levers. Worst case we submit the best of CPU-only and accelerated, and the MRD claim, made in MRD mode, still holds |
| 2 | ~~Two grader details unknown: source build or committed binary, and root for our process~~ Resolved 2026-11-13: built from source, runs as root (section 13) | | |
| 2a | CPU-only does not finish the benchmark in the 1-hour limit at the graded speed (measured: 22 of 50 items) | No score at all until the accelerator gives at least 2.25x | The first accelerated submission is the first one that can score. Prioritise end-to-end speed over features for G1. **Retired 2026-11-17:** the first accelerated graded run (`5fedcf69`) finished all 50 items in 13.1 min, against 22 of 50 in an hour CPU-only (#28) |
| 3 | Pinned memory for the weights (about 309 MiB for model M, 500 MiB for Qwen2.5-0.5B) | Without it there is no zero-copy path | Several CMA buffers from our driver, matrices split by rows across them, so a fragmented region still works: 1 GB of CMA on both boards, and a single 700 MB block no longer allocates after a few hours of uptime [M 2026-11-14]. Fallbacks: huge pages (#48, needs a chunk table in the IP), or the smaller Q4_0 model |
| 3a | Our kernel module does not load on the grader (a clash with PYNQ's UIO node), or leaves something behind when the grader removes it | No accelerator, so no score | The kernel is the same build on both boards (confirmed 2026-11-13), so we build against ours; probe touches no hardware; test `insmod`, overlay and repeated unload on our board; the HAL falls back to the CPU and logs why |
| 4 | PS configuration after run-time bitstream load (HP width, clocks) | Silent data corruption or a hung master | B2 is a checksum test for exactly this. The tutorial's boot-time flow is the fallback |
| 5 | Vendor FP cores block ASIC synthesis | Area and power numbers are a graded requirement | Start the DC flow in week 2 on the v1 RTL, not at the end |
| 6 | One shared board, three people | A bad overlay or a hung job blocks everyone | Board etiquette, a load and unload script, a short booking note in the team channel, host-side tests for everything that does not need hardware |
| 7 | Numerical differences change benchmark answers | Accuracy is graded | Validate mode and CPU-against-accelerated score comparison at every pass |
| 8 | Upstream moved (tiled path, repack) so the hook is bypassed for some tensors | Silent loss of speed | Counters per tensor; acceptance test that every Q8_0 matrix reaches the hook |
| 9 | Schedule: one week to the first iteration, four to the deadline | | Cut line for Nov 17 stated in section 10.2. Freeze on Dec 7. Passes 3 and later are optional by design |

---

## 11. Decisions in one table

| Decision | Recommendation | Main tradeoff |
| --- | --- | --- |
| Model | G2 (2026-11-18): **two lines, Q4_0 and Q8_0.** Our fine-tuned tiny-lm-8M (iteration 5: 32.4 at 61.36 tok/s, on the front) is the base, made more accurate by further fine-tuning and larger at Q4 (#26). Each format runs on its own v3 accelerator and HAL version (#81, #30, #31) | Two cores and two HAL versions to verify |
| Final design | None to choose: grading takes the best submitted point. Each iteration that improves on the front is submitted | More graded runs to track (`soc/model/models.md`, `iterations.csv`) |
| Accelerator boundary | Whole Q8_0 GEMV per job | More hardware control logic than a dot product |
| More kernels | Only when the accelerated profile shows one above 5% | May leave some speed unused |
| Weight access | Accelerator reads repacked weights from pinned DDR as AXI master | Load-time copy, extra memory, needs root |
| Pinned memory | Several CMA buffers from our kernel driver, matrices split by rows across them; huge pages as contingency | A kernel module to maintain (same kernel on both boards) |
| Control and completion | Registers through the driver's `mmap`, polling | One busy core during jobs |
| HAL location | In-tree `ggml/src/ggml-cpu/soc-accel/`, one hook, CMake option | Small conflict surface on upstream cherry-picks |
| Failure policy | Fall back to CPU, count it, strict mode for tests | A silent fallback could hide a broken accelerator; counters and tests cover it |
| Bitstream loading | Run time (PYNQ or `fpga_manager`); tutorial flow as fallback | PS settings must be verified after load |
| Vivado | Tcl-scripted | Slower to start than the GUI |
| Virtual platform | Not extended | Integration bugs found on hardware |
| ASIC estimates | DC with FreePDK45, DesignWare FP substitutes | Costed FP units differ from the FPGA ones |

---

## 12. PRD

The spec's first activity is a PRD, and the references are `project-documents/prd_overview.pdf`
(what a PRD must address) and `project-documents/ip_camera_prd.pdf` (a worked example). Ours goes in
`project-documents/PRD.md`, drafted by Nov 17 and updated with measured numbers at each gate. It
says what the product must do; this plan says how. Outline, following the two references:

1. Overview: scope, acronyms.
2. Product concept and perspective: an edge-LLM SoC, compared with running the same model on the
   ARM alone. Build versus buy: llama.cpp, the A53 and standard AXI infrastructure are bought; the
   accelerator and its HAL are built.
3. Requirements, each justified and marked essential, desirable or optional, with a priority.
   Essential: the four MRD metrics and the submission rules. Desirable: beating the four-core CPU,
   a place on the Pareto front. Optional, kept with the reason for their low priority: more kernels,
   Q4_0, multi-column prefill, a larger model.
4. Performance requirements, quantified (tok/s in MRD mode and at full speed, score, item and run
   time limits, memory).
5. Strawman design: system and software block diagrams (sections 5 and 6 of this plan).
6. Software tasks, hardware tasks, tools.
7. Constraints: 2 GB memory, ZU3EG resources, model as a public GGUF download, no setup script, one shared board.
8. Development plan and schedule (section 10), critical success factors (the risk table).

---

## 13. Answers received and what is still open

Answered on 2026-11-10 and folded into the sections above:

| Question | Answer | Effect on the plan |
| --- | --- | --- |
| `submission.json` | Example and `submission.schema.json` in the repo root, generator in `scripts/make_submission.py` | Section 3.2. The model is any GGUF at a public URL, with its hash; it may be one we build and host |
| Grader environment | Runs on a real board from the JSON; permissions for that are in place; no setup script, only the bitstream | At the time: no kernel module, overlay or boot change on the graded path. **Superseded 2026-11-13:** a module and an overlay are allowed through `submission.json`'s `kernel` block (the kernel-module row below; section 5.4) |
| Ranking | Pareto front of speed against accuracy; model choice is free | Section 4.1 |
| Dates | Only Dec 8 is fixed; first design iteration by Nov 17 | Section 10.2 |
| PRD | Reference documents added | Section 12 |
| Board | sudo available to the team on our board (not on the grader's, see below) | Privileged bring-up steps can proceed, still asking before each change to the shared board |
| Tutorial and PetaLinux | `Board_demo` is public; PetaLinux on the LRC servers, which share storage | Sections 7.2 and 7.3 |
| Lab 1 conditions | Four cores, per the handout | Section 2.3 |
| ASIC method | DC with FreePDK45 is acceptable | Section 9 |
| Availability | Everyone available remotely throughout | Three tracks run in parallel from day one |
| Grader privileges (2026-11-12) | No sudo, no setup, no kernel module; the bitstream is loaded as a PYNQ overlay (a `.dtbo` may be arranged with the staff). `llama-server` runs as root and may allocate contiguous CMA. The accelerator is a bus master; everything inside the `llama-server` that `benchmark.py` builds and runs; polling is fine for DMA and completion | At the time: `/dev/mem`, huge pages, `pagemap`, polling, no driver. **Superseded** by the kernel-module row below (2026-11-13) |
| Kernel module (2026-11-13) | Allowed: commit a `.ko` and a `.dtbo` and name them, with their sha256, in an optional `kernel` block of `submission.json`. The grader `insmod`s the module, then applies the overlay | Section 5.4 is now built on it: a driver that allocates the weight buffers from CMA (1 GB on both boards; several buffers, since the region fragments) and gives `llama-server` their physical addresses, with no `nr_hugepages` change and no chunk table. The grader runs the same kernel as our board, `5.15.19-xilinx-v2022.1` (confirmed 2026-11-13). The grader loads the bitstream first, then `insmod`s the module and applies the overlay, and removes the module after the run (confirmed 2026-11-13). Our schema and scripts accept the block (FINAL_PROJECT_CONTEXT.md) |
| Grader build (2026-11-12) | The default CMake flow of our repository; no extra defines | `GGML_SOC_ACCEL` defaults ON (section 6) |
| Time limit (2026-11-12) | 1 hour per run, not counting download and build (was 30 minutes) | Sections 3.1 and 9.1 |
| Grader CPU (2026-11-12) | One core at 300 MHz, the MRD configuration; the harness passes `-t 1 -tb 1` | Section 1: the CPU alone is expected to miss 0.5 tok/s here, so the accelerator carries the speed score. Compare against our board's MRD-mode runs |
| Results | Published daily at <https://github.com/ECE382M-20/results> | Our runs appear under `results/group-2/`; each score is recorded on its submission issue. A run that times out gets no entry |
| First graded run and diagnostic (2026-11-13) | Timed out at the 1-hour limit after 22 of 50 items. `soc_diag.txt`: root, `/dev/mem` and `pagemap` open, `nr_hugepages` writable, CMA 1 GB, one core at 300 MHz (FINAL_PROJECT_CONTEXT.md) | Section 5.4: every pinned-memory mechanism is available. Section 10.3: CPU-only cannot score; the accelerator must reach at least 2.25x |
| First accelerated graded run (2026-11-17) | `5fedcf69`: GEMV v1 at 150 MHz, the HAL and `soc_accel.ko`, Qwen2.5-0.5B Q8_0. Passed: **score 52.4, 2.71 tok/s** [M, `results/group-2/5fedcf6998a7.json`]. All 50 items in 687 s of item time (hellaswag 10.4 s, arc_easy 7.0 s, ifeval 33.8 s per item), 13.1 min wall, against about 160 s per item CPU-only. Grader environment: fclk0 149.9985 MHz, IP blocks `soc_gemv_0` and the PS, module unloaded cleanly, PL 50 to 53 °C | Differences from our board: the server was ready in 59.4 s, against 30.1 s in our MRD run (#80). 2.71 tok/s over the benchmark, against 3.24 tok/s in our 8-token MRD sample: consistent, since the benchmark's chat prompts and outputs are longer [E]. The grader reports part `xczu3eg-sbva484-1-i` (industrial temperature grade); we build for `-1-e`, the same speed grade. The score is 52.4 against Lab 1's CPU-only 51.4 (four cores). There is no per-item CPU-only score to compare, because the CPU-only run was never published. Risk 2a in section 10.3 is retired |

Still open. None of these needs an answer before work starts; each has a task that resolves it:

1. **Source build or committed binary:** resolved. The grader builds from source with our CMake
   defaults (above), then runs `llama-server` from the job directory, one thread, chat mode
   (FINAL_PROJECT_CONTEXT.md). No committed binary is needed.
2. **Privileges:** resolved, and measured by our diagnostic: root, `/dev/mem`, `pagemap` and
   `nr_hugepages` all available. Whether reserving huge pages from inside `llama-server` is
   acceptable now matters only for the fallback (section 5.4); the main path is our driver.
3. **Board state:** mostly the same as the team boards, run at **one core, 300 MHz** (the MRD
   configuration), and the harness passes `-t 1`. CMA was the one difference (1 GB on the grader,
   128 MB on ours); ours now has 1 GB too (`cma=1024M`, 2026-11-13).
4. **Switching our board between MRD mode and full speed** is approved. Graded numbers are always
   MRD mode (question 3), so compare against our board's MRD runs. It is at one core, 300 MHz
   now; the measurement scripts set and record the mode for every run.
5. **Our logs:** the grader publishes only the harness's stdout, but the staff shared our run's
   log and `soc_diag.txt` on request (2026-11-13). Ask again when a run needs it; the diagnostic can
   now be turned off (#5 step 5).
