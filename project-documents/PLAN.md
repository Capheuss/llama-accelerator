# Final Project Plan: Edge-LLM SoC on the Ultra96

ECE382M.20 Fall 2026, Team 2. Due **2026-12-08**. Status: draft for team review, written 2026-11-10, revised the same day with the answers recorded in section 13.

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
   structure (HLS IP, AXI-Lite control on HPM0) plus an AXI master on HP0. The graded path uses no
   interrupt and no kernel driver: software polls (section 5.4).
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

---

## 2. Facts established

### 2.1 Board (read-only inspection, 2026-11-10) [M]

| Item | Value |
| --- | --- |
| SoC / CPU | ZU3EG, 4x Cortex-A53 r0p4, NEON (`asimd`), no `asimddp` (no int8 dot-product extension) |
| CPU frequency steps | 300, 400, 600, 1200 MHz; governor `userspace` |
| **Current state** | **CPU 0 only online, at 300 MHz** (the Lab 1 profiling setting; uptime 67 days) |
| Memory | 1986 MB total, about 1640 MB available, no swap |
| CMA | Was 128 MB (`CONFIG_CMA_SIZE_MBYTES=128`, no `cma=`). **Now 1 GB, like the grader's**, through `cma=1024M` in `/boot/uEnv.txt` (2026-11-13). A single 700 MB buffer allocates in 0.27 s; 960 MB fails (FINAL_PROJECT_CONTEXT.md) |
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
`mul_mat`. Nothing else exceeds 1.4%.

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
| Lab 3 driver | Interrupt handling pattern, timeout and error paths | Not on the hot path (section 5.4) |
| Lab 3 HAL | Eligibility checks, validation mode (compare against the CPU kernel), counters | Hook moves to `mul_mat`. Fallback instead of abort. No `llama-arg.patch` |
| Lab 3 virtual platform | Cited as prior co-verification; its test suites remain the reference for protocol tests | Not extended (section 8) |

### 5.3 Accelerator datapath

```
 DDR (weights, repacked)        local memory            DDR (results)
        |                       activation int8 + scales     ^
   AXI master read (HP0, later HP0+HP1)        |              |
        v                                      v              |
   stream reader --> block aligner --> 32x int8 MAC --> FP scale + accumulate --> AXI master write
        ^                                                                              |
   job registers (AXI-Lite on HPM0): weight address, rows, cols, activation address, result address, START
                                                                 DONE / ERROR / IRQ <--+
```

- One job: load the activation once (at most 4,864 values and 152 scales), then stream every row.
- Throughput target: one block (32 MACs) per cycle. At 100 MHz that is 3.2 GMAC/s, already at or
  above what one HP port can deliver, so the datapath is not the bottleneck. Width beyond 32 only
  pays with a second read port.
- Local memory: activation only, about 5 KB. That keeps the ASIC area small.
- Results are FP32 per row. Summation order differs from NEON, so results match the CPU within a
  tolerance, not bit for bit (same as Labs 2 and 3).

### 5.4 ARM-FPGA communication

The tutorial's structure is kept: an HLS IP with an AXI-Lite slave on `M_AXI_HPM0_FPD`, its
interrupt on `pl_ps_irq0`, a 100 MHz PL clock from the PS. We add an AXI master to `S_AXI_HP0_FPD`,
which Lab 3 extra credit 3(f) already modeled.

| Decision | Recommendation | Tradeoff |
| --- | --- | --- |
| Where weights live | **Copy all eligible weight tensors once at model load into physically pinned memory, in an accelerator-friendly layout** (row-aligned, scales separated from values). The accelerator reads them by physical address | Costs load time (about 0.7 GB copied once) and memory (the GGUF stays in page cache, which the kernel can evict). In return the hot path has no copies, and the hardware needs no 34-byte block parser |
| How to get pinned physical memory | **2 MB huge pages plus `/proc/self/pagemap`**, with a small chunk table in the accelerator that translates a job's offset to a physical address. `llama-server` reserves the pages itself at start (`/proc/sys/vm/nr_hugepages`), which needs root but no kernel, device-tree or boot change, and so fits the no-setup-script rule | More logic than one contiguous buffer, and bursts must split at chunk boundaries. The alternative is one 700 MB contiguous CMA buffer: no chunk table, and the course allows CMA allocations. Both the grader's board and ours have 1 GB of CMA, and a 700 MB buffer allocates on ours (see below) |
| Activation and results | Small shared buffers in the same pinned memory; the accelerator reads and writes them as AXI master | Writing 4,864 bytes through AXI-Lite would cost over a thousand register writes per job |
| Control | Memory-mapped registers from user space through `/dev/mem` | Needs root. A kernel character driver (the Lab 3 and tutorial pattern) adds a system call and an interrupt per job and would have to be inserted on the grader's board, which the no-setup-script rule excludes |
| Completion | **Poll the status register** in the submitting thread, for DMA and compute alike | Burns one core while waiting. With four cores, the other three are idle during a job anyway, and in MRD mode the single core has nothing else to do. The course confirmed polling is acceptable (section 13). Interrupts are not used on the graded path: they would need a driver or a device-tree overlay, which cannot be installed without sudo |
| Kernel driver | Keep the tutorial's `fpga_drv.ko` flow for the first bring-up only (section 7.3) | We exercise the course flow once, then leave the kernel out of the hot path |
| Threads | Thread 0 submits the whole GEMV; other threads skip the op | Simple and correct. A hybrid split (CPU threads take some rows) would compete for the same DDR bandwidth; leave it as a late experiment |
| Failure | Device missing at start: log once, run on the CPU. Job error or timeout: log, disable the accelerator, redo that op on the CPU | Lab 3 aborted on failure, which is right for a lab and wrong for an unattended grader. A strict mode (`SOC_ACCEL_STRICT=1`) restores abort for tests, and counters printed at exit show whether any fallback happened |

**Confirmed by the course (2026-11-12):** no sudo and no setup step on the grader, but
`llama-server` runs as root. So this table works as written: `/dev/mem` for the registers, huge
pages and `pagemap` for pinned memory, and contiguous CMA allocations are allowed too. The
accelerator is a bus master that works from DDR on its own; the CPU only sets up each job and polls.
Everything lives inside the `llama-server` that `benchmark.py` builds and runs: no driver, no
interrupt. Root is needed: on our board, as user `xilinx`, `/dev/mem` is `root:kmem 0640`,
`/dev/uio*` and `/dev/dma_heap/*` are `root 0600` [M 2026-11-12], so tests of this path on our board
run under `sudo`.

**Measured on the grader (our `soc_diag.txt`, shared by the staff 2026-11-13):** the process is
`root`; `/dev/mem` and `/proc/self/pagemap` open; `nr_hugepages` is writable, with no pages reserved
yet; `/dev/dma_heap` has `reserved` and `system`; `CmaTotal` is 1 GB; `MemAvailable` is 1.6 GB of
2 GB. Every mechanism in this table is available there.

Two ways to get the pinned weights, both open until the staff answer the first point:

| Option | For | Against |
| --- | --- | --- |
| **Huge pages** (this table) | Works on both boards, so everything we test is what the grader runs. Aayush's helper (#11, #48) already proves it on ours | Needs a chunk table in the accelerator. Writing `nr_hugepages` is a system setting, and the staff are wary of environment changes beyond the overlay: asked, not yet answered. Reserving about 350 contiguous 2 MB pages can fail if memory is fragmented, so the start-up must fall back cleanly |
| **One CMA buffer** (about 700 MB) | No chunk table: one base address, plain bursts. The course already allows CMA, and a kernel module may allocate it (section 13). Both boards have 1 GB, and 700 MB allocates on ours in 0.27 s [M 2026-11-13] | Getting a physical address needs a driver interface that reports it (our module, or XRT's `zocl` as PYNQ uses); `dma_heap` buffers do not expose one. The largest size that allocates is between 700 and 960 MB, so little headroom beyond the weights. It also leaves about 1 GB outside CMA for the kernel, `llama-server`, the rest of the model and the KV cache |

Recommendation: keep huge pages as the primary path, since it is testable end to end, and keep the
HAL's memory layer able to use one CMA buffer as well. Ask the staff: (a) whether writing
`nr_hugepages` from `llama-server` is allowed. (b) is resolved: our team board now has 1 GB of CMA too.
Since kernel modules became allowed (section 13), the preferred order is the reverse: a driver that
allocates one CMA buffer first, huge pages (#48) as the fallback. Rewriting this section around the
driver is the next step.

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
   - `soc_accel.c`: eligibility (Q8_0 weights, F32 contiguous activation, supported sizes),
     activation quantization, job build, result copy, fallback, counters, validation mode.
   - `soc_accel_arena.c`: huge-page arena, weight repacking, tensor-to-offset map.
   - `soc_accel_dev.c`: register access and polling. A second backend, `soc_accel_model.c`, runs
     the C golden model in software so the whole HAL path runs on the x86 host and in tests.
2. One hook at the top of `ggml_compute_forward_mul_mat` in `ggml-cpu.c`, before the tiled check:
   `if (ggml_soc_accel_mul_mat(params, dst)) return;` inside `#ifdef GGML_SOC_ACCEL`. This is the
   same pattern upstream uses for the tiled path, so it survives upstream changes.
3. CMake option `GGML_SOC_ACCEL`, **default ON**, because the grader builds with our CMake defaults
   and passes no flags (section 13). The HAL finds no device on a host or a board without our
   bitstream and runs on the CPU, so ON is safe everywhere. `-DGGML_SOC_ACCEL=OFF` gives stock
   llama.cpp, our CPU baseline from the same commit.
   - The other defaults matter too. `GGML_LLAMAFILE` (ON in llama.cpp) and `GGML_CPU_REPACK` (ON)
     can take a matmul before the usual `vec_dot` path. For Q8_0 on the Cortex-A53 neither does:
     `sgemm`'s Q8_0 kernel needs `__ARM_FEATURE_DOTPROD`, and repack's Q8_0 layouts need run-time
     dotprod or i8mm, which ARMv8.0 lacks. Our hook sits at the top of
     `ggml_compute_forward_mul_mat`, before `sgemm` in any case. A repacked tensor would skip that
     function entirely, so a port check below covers it.
4. Runtime control by environment variable (`SOC_ACCEL=off|on|validate`), not new CLI flags, because
   the harness launches `llama-server` itself.
5. Leave `../Lab3/part4/vec_dot_hal` untouched. It is a submitted lab pinned to d25aae84, which is
   still in history if anyone needs to rebuild it.

Tradeoff: an in-tree hook means a conflict if we later cherry-pick upstream changes to
`ggml_compute_forward_mul_mat`. One guarded line keeps that cost low. We do not plan to track upstream.

Port checks that become acceptance criteria: the hook is reached for every Q8_0 weight matrix in
Qwen2.5-0.5B (neither tiled, `sgemm`, repack nor KleidiAI takes it first); multi-threaded runs do
not deadlock on the op barrier; `SOC_ACCEL=validate` reports zero out-of-tolerance rows.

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
  tests/      on-board unit tests, bandwidth test, scripts for MRD mode and full mode
  model/      performance, power and area model (Python), measurement logs as CSV
  asic/       DC scripts and reports
submission.json            (when the schema is known)
ggml/src/ggml-cpu/soc-accel/   the HAL
```

Vivado and HLS run from Tcl, not the GUI, so any of us can rebuild from a clean clone. Tool
projects go under `/misc/scratch`, logs under the project `logs/` directory, both git-ignored.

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
4. **Linux side:** root process maps the registers, reserves huge pages, builds the arena. For the
   tutorial bring-up only: build `fpga_drv.ko` on the board with `-fno-stack-protector`, `insmod`,
   check `dmesg` and the device-tree node.

### 7.3 Bring-up order

Each step has one new thing in it. Every step that changes the board needs the owner's go-ahead
(bitstream load, `insmod`, huge pages, CPU hot-plug, frequency).

| Step | What | Proves |
| --- | --- | --- |
| B0 | CPU-only `llama-server` from this repo, benchmark at full speed and in MRD mode | Cross-build, harness, baselines |
| B1 | Tutorial `hls_macc` example (`github.com/gerstl/Board_demo`) end to end. Its `fpga_drv.c` has a `NO_DTS` build with a hard-coded base address and interrupt, so it can run against a run-time-loaded bitstream without a new device tree | HLS export, Vivado, bitstream load, driver, interrupt on this board image |
| B2 | DDR reader test IP: AXI master reads N bytes from a physical address and checksums them; software checks the sum and times it | HP port config, huge-page physical addresses, **measured read bandwidth** (one port, then two) |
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
- Validate by predicting tok/s for a configuration before measuring it. A prediction off by more
  than 20% means the model is missing a term.
- Use it for three things: the MRD claim (300 MHz, one core), choosing the next optimization, and the
  1-hour budget.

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
| Tue Dec 8 | **M5: due** | Final measurements and metrics on the frozen design (both board modes, area, power, timing), then the final Classroom 50 push |
| Mon Dec 7 | M4: freeze | Final bitstream, model and software chosen and verified. Only measurement, packaging and documentation after this |
| Sun Nov 29 | M3 | Pass 3 done (G3). Performance, power and area model complete with real numbers |
| Mon Nov 23 | M2 | Pass 2 done (G2), model and quantization decision made. First ASIC synthesis numbers |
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
| 2a | CPU-only does not finish the benchmark in the 1-hour limit at the graded speed (measured: 22 of 50 items) | No score at all until the accelerator gives at least 2.25x | The first accelerated submission is the first one that can score. Prioritise end-to-end speed over features for G1 |
| 3 | Pinned memory for 0.7 GB of weights | Without it there is no zero-copy path | Huge pages (proven on our board, #48; writable on the grader, policy question open). Fallbacks: one CMA buffer (the grader has 1 GB), or the smaller Q4_0 model |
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
| Model | Qwen2.5-0.5B-Instruct Q8_0 now; Q4_0 decided at G2 on measured data | First accelerated numbers may trail the CPU |
| Accelerator boundary | Whole Q8_0 GEMV per job | More hardware control logic than a dot product |
| More kernels | Only when the accelerated profile shows one above 5% | May leave some speed unused |
| Weight access | Accelerator reads repacked weights from pinned DDR as AXI master | Load-time copy, extra memory, needs root |
| Pinned memory | Huge pages with a chunk table | More logic than one contiguous region |
| Control and completion | User-space registers, polling | One busy core during jobs; needs root |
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
| Grader environment | Runs on a real board from the JSON; permissions for that are in place; no setup script, only the bitstream | No kernel module, overlay or boot change on the graded path (section 5.4) |
| Ranking | Pareto front of speed against accuracy; model choice is free | Section 4.1 |
| Dates | Only Dec 8 is fixed; first design iteration by Nov 17 | Section 10.2 |
| PRD | Reference documents added | Section 12 |
| Board | sudo available to the team on our board (not on the grader's, see below) | Privileged bring-up steps can proceed, still asking before each change to the shared board |
| Tutorial and PetaLinux | `Board_demo` is public; PetaLinux on the LRC servers, which share storage | Sections 7.2 and 7.3 |
| Lab 1 conditions | Four cores, per the handout | Section 2.3 |
| ASIC method | DC with FreePDK45 is acceptable | Section 9 |
| Availability | Everyone available remotely throughout | Three tracks run in parallel from day one |
| Grader privileges (2026-11-12) | No sudo, no setup, no kernel module; the bitstream is loaded as a PYNQ overlay (a `.dtbo` may be arranged with the staff). `llama-server` runs as root and may allocate contiguous CMA. The accelerator is a bus master; everything inside the `llama-server` that `benchmark.py` builds and runs; polling is fine for DMA and completion | Section 5.4 works as written: `/dev/mem`, huge pages, `pagemap`, polling; no driver, no interrupt |
| Kernel module (2026-11-13) | Allowed: commit a `.ko` and a `.dtbo` and name them, with their sha256, in an optional `kernel` block of `submission.json`. The grader `insmod`s the module, then applies the overlay | Section 5.4 gains an option: a driver that allocates the weight buffer from CMA (1 GB on the grader) and gives `llama-server` its physical address. That needs no `nr_hugepages` change and no chunk table, and interrupts become possible. Still unknown: the grader's kernel release, the load order, and whether the module is removed after a run. Our schema and scripts accept the block (FINAL_PROJECT_CONTEXT.md) |
| Grader build (2026-11-12) | The default CMake flow of our repository; no extra defines | `GGML_SOC_ACCEL` defaults ON (section 6) |
| Time limit (2026-11-12) | 1 hour per run, not counting download and build (was 30 minutes) | Sections 3.1 and 9.1 |
| Grader CPU (2026-11-12) | One core at 300 MHz, the MRD configuration; the harness passes `-t 1 -tb 1` | Section 1: the CPU alone is expected to miss 0.5 tok/s here, so the accelerator carries the speed score. Compare against our board's MRD-mode runs |
| Results | Published daily at <https://github.com/ECE382M-20/results> | Our runs appear under `results/group-2/`; each score is recorded on its submission issue. A run that times out gets no entry |
| First graded run and diagnostic (2026-11-13) | Timed out at the 1-hour limit after 22 of 50 items. `soc_diag.txt`: root, `/dev/mem` and `pagemap` open, `nr_hugepages` writable, CMA 1 GB, one core at 300 MHz (FINAL_PROJECT_CONTEXT.md) | Section 5.4: every pinned-memory mechanism is available. Section 10.3: CPU-only cannot score; the accelerator must reach at least 2.25x |

Still open. None of these needs an answer before work starts; each has a task that resolves it:

1. **Source build or committed binary:** resolved. The grader builds from source with our CMake
   defaults (above), then runs `llama-server` from the job directory, one thread, chat mode
   (FINAL_PROJECT_CONTEXT.md). No committed binary is needed.
2. **Privileges:** resolved, and measured by our diagnostic: root, `/dev/mem`, `pagemap` and
   `nr_hugepages` all available. Left to confirm with the staff: whether reserving huge pages from
   inside `llama-server` is acceptable (section 5.4).
3. **Board state:** mostly the same as the team boards, run at **one core, 300 MHz** (the MRD
   configuration), and the harness passes `-t 1`. CMA was the one difference (1 GB on the grader,
   128 MB on ours); ours now has 1 GB too (`cma=1024M`, 2026-11-13).
4. **Switching our board between MRD mode and full speed** is approved. Graded numbers are always
   MRD mode (question 3), so compare against our board's MRD runs. It is at one core, 300 MHz
   now; the measurement scripts set and record the mode for every run.
5. **Our logs:** the grader publishes only the harness's stdout, but the staff shared our run's
   log and `soc_diag.txt` on request (2026-11-13). Ask again when a run needs it; the diagnostic can
   now be turned off (#5 step 5).
