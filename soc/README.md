# soc/

Everything for the accelerator that is not llama.cpp source: HLS, Vivado, the committed bitstreams, the
kernel driver, board software, tests, the performance model and the ASIC estimate. The HAL that calls the
accelerator from llama.cpp lives in `ggml/src/ggml-cpu/soc-accel/`. The design and its reasoning are in
[PLAN.md](../project-documents/PLAN.md) (layout in section 7.1).

## The designs

Each design is its own core and bitstream in [overlay/](overlay/), 250 MHz with its AXI masters straight on the
Ultra96's ZU3EG: v2 and v3 have one, on HP1; v4 has two, `m_axi_gmem` on HP0 and the weight reader's `m_axi_gmemw` on
HP1. Measured on the board in MRD mode (one A53 at 300 MHz) [M]:

| Design | What runs in the PL | Utilization | On the board |
| --- | --- | --- | --- |
| **v2** ([hls/gemv_v2/](hls/gemv_v2/), #75) | Q8_0 x Q8_0 GEMV, FP32 sums, up to 8 vectors a job | 22,515 LUTs, 239 DSPs | 3.81 GB/s; graded iteration 5 (tiny-lm-8M fine-tuned Q8_0): **61.36 tok/s, score 32.4** |
| **v3 A16Q4** ([hls/gemv_v3/A16Q4/](hls/gemv_v3/A16Q4/), #81) | Q4_0 x A16 GEMV, exact fixed point, **and the whole model** (one token a job) | 35,889 LUTs, 129 DSPs, 47 BRAM tiles | accel-lm-5M QAT Q4_0: **852 us + 1.0 us x position a token**, about 1,150 tok/s from the engine alone, bit exact |
| **v3 A16Q8** ([hls/gemv_v3/A16Q8/](hls/gemv_v3/A16Q8/), #81) | Q8_0 x A16 GEMV, exact fixed point, and the whole model | 34,591 LUTs, 143 DSPs, 52.5 BRAM tiles | accel-lm-5M Q8_0: **1,396 us + 1.0 us x position**, about 690 tok/s; tiny-lm-8M fine-tuned Q8_0 (6 layers): 2.39 ms, bit exact |
| **v4 A16Q4** ([hls/gemv_v4/A16Q4/](hls/gemv_v4/A16Q4/), #125) | v3 A16Q4 with the v4 engine: a weight reader on a second AXI master (HP1) feeding a weight FIFO (4,096 beats here), GEMV results straight into the next step's element work, SwiGLU in the up projection | 54,527 LUTs, 128 DSPs, 57.5 BRAM tiles | gen-L2nm-ow8: **564.7 us + 0.729 us x position a token**, `benchmark.py` **1,331.0 tok/s** (v3: 1,220.73), bit exact |
| **v4 A16Q4, A8 KV** (the same, `-DSOC_GEMV_KV8=1`, #125) | v4 with the KV cache in A8 (304-byte records, 16 lanes a beat in attention) | 55,891 LUTs, 192 DSPs, 57.5 BRAM tiles | gen-L2nm-ow8: **563.3 us + 0.397 us x position**, `benchmark.py` **1,377.9 tok/s**, score 32.9, bit exact with the golden A8 model |
| **v4 A16Q4, A8 KV, 1,024-beat FIFO** (the default since #128; **submitted, iterations 9 to 12; iteration 12 is the final submission**) | the same with a quarter of the weight FIFO, so the ASIC estimate fits 0.5 mm² | 56,004 LUTs, 192 DSPs, 47 BRAM tiles | gen-L2nm-ow8: **571.6 us + 0.393 us x position**, **graded, iteration 9: 1,368.44 tok/s, score 32.9** (board beforehand 1,366.8; 4,096 beats in the same session: 1,380.3), bit exact |

The v3 designs share the whole-model engine ([hls/gemv_v3/engine/](hls/gemv_v3/engine/)): embedding, every
layer's RMSNorm, attention with RoPE and the KV cache, SwiGLU and the residuals, and the logits, one job per
token; the interface is [docs/INTERFACE.md](docs/INTERFACE.md) section 11. Through the HAL of #31 (PR #111,
not yet submitted), `benchmark.py` in MRD mode measured accel-lm-5M QAT Q4_0 on A16Q4 at 403 tok/s (score
100.0), and tiny-lm-8M fine-tuned Q8_0 on A16Q8 at 240 tok/s (score 32.4, iteration 5's model at 3.9 times its
graded speed).

### The final design's layout (ASIC estimate, #27, #33)

The submitted design (iteration 9, and iterations 10 to 12 with PR #132's HAL; iteration 11 graded 32.9 at 1,455.21 tok/s, and iteration 12, with the one-layer gen-L1nm-ow8, 23.0 at 1,832.10 tok/s) is **v4 A16Q4 with the A8 KV cache and a 1,024-beat weight FIFO**
(`soc/model/final_design.md`); iterations 7 and 8 were v3 A16Q4. [asic/](asic/)'s `run_asic.sh` synthesizes a design's logic
with Genus in NanGate45 (FreePDK45), models its memories with CACTI, measures power over real token jobs, and scales to
28 nm. The diagram draws the design as a square to scale, each IP block's parts as rectangles of their area, and the
MRD's 0.5 mm² as a bar and a dashed square on the same scale.

| | Area, 45 nm | **Area, 28 nm (ideal)** | Power, 45 nm (real tokens) | Energy per token, 45 nm | Timing at 250 MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v4 A16Q4, A8 KV, 1,024-beat FIFO (submitted)** | 1.230 mm² | **0.480 mm²** | **88.5 mW** (50.9 at 28 nm) | 48.7 uJ | met, +0.52 ns |
| v3 A16Q4 (iterations 7 and 8; #27's flow, high level only) | 0.943 mm² | 0.368 mm² | 72.6 mW | 58.1 uJ | met, +0.27 ns |

The submitted design is within the MRD's 0.5 mm² and 100 mW; with #125's 4,096-beat weight FIFO it was 0.589 mm², so
#128 made the FIFO 1,024 beats (about 1% of `benchmark.py`, measured). The v3 row is the earlier design under the
earlier flow, for scale only: #128's flow also models v4's RAM-based stream FIFOs and its second AXI master's buffer as
memories, so the two rows are not an exact comparison. [M] for the synthesis, the memory models and the power (Genus with the switching
activity of real tokens, clock gating); [E] for the 28 nm scaling (logic x (28/45)², memories from CACTI's 32 nm x
(28/32)²; power, dynamic x 0.41: 50.9 mW for the submitted design, v3 about 42 mW). Method in `asic/README.md`. The numbers are the accelerator's logic and
on-chip memories only: the weights, KV cache and logits live in DDR, which is neither in the area nor, its traffic, in the power.

![v4 A16Q4 A8 KV, 1,024-beat FIFO: area by block, 28 nm](asic/area_breakdown_v4_A16Q4_kv8_wq1024_28nm.png)

The same at 45 nm: [asic/area_breakdown_v4_A16Q4_kv8_wq1024_45nm.png](asic/area_breakdown_v4_A16Q4_kv8_wq1024_45nm.png); v3 A16Q4's: [asic/area_breakdown_A16Q4_28nm.png](asic/area_breakdown_A16Q4_28nm.png), [asic/area_breakdown_A16Q4_45nm.png](asic/area_breakdown_A16Q4_45nm.png).

## Directories

| Directory | Contents | Issues |
| --- | --- | --- |
| [docs/](docs/) | `INTERFACE.md`, the accelerator interface: registers, records, the v1/v2 GEMV job, and v3 (section 11: the designs, the standalone job, the token job, the model image, the KV cache); `HAL_ACCEPTANCE.md` | #9, #81 |
| [golden/](golden/) | The golden models the hardware matches: v2's GEMV (`gemv_q8_0`), v3's exact fixed-point GEMV (`gemv_exact`, Q8_0 and Q4_0 x A16) and the whole-model engine (`engine`); the register and v3 headers (`soc_accel_regs.h`, `soc_accel_v3.h`); #104's golden vectors and their tools | #9, #10, #13, #81, #104 |
| [hls/](hls/) | Vitis HLS cores, testbenches and `run_hls.tcl`: `gemv/` (v1), `gemv_v2/`, `gemv_v3/` (`A16Q4/`, `A16Q8/`, the shared `engine/`), `gemv_v4/` (#125: `A16Q4/` and its `engine/`), `ddr_reader/` (#16's bandwidth probe), `hls_macc/` (the course tutorial) | #12, #16, #75, #81 |
| [vivado/](vivado/) | `build.sh` and `build.tcl`: block design to bitstream and hwh, with an HLS run first if asked | #7, #16, #17 |
| [overlay/](overlay/) | Committed build outputs, each with its `.build.txt` (commit, timing, hashes): `llama_accel_v4_A16Q4_kv8_wq1024` (the submitted one), `llama_accel_v4_A16Q4_kv8` (#125's 4,096-beat FIFO), `llama_accel_v2`, `llama_accel_v3_A16Q4`, `llama_accel_v3_A16Q8`, v1's `llama_accel`, the idle `hls_macc` | #4, #7, #17, #75, #81, #125 |
| [driver/](driver/) | `soc_accel.ko` and its device tree overlay: CMA buffers and the register window, loaded by the grader | #64, #77 |
| [sw/](sw/) | Bitstream load (`load_overlay.sh`, as the grader does it), PS checks, bring-up tools, `BRINGUP.md` | #6, #8, #11 |
| [tests/](tests/) | `accel/accel_test` (every core, the standalone job and the token job, bit for bit on the board), `run_bench.sh` (`benchmark.py` with its conditions logged), the board mode scripts | #2, #18, #35, #81 |
| [sim/](sim/) | The HAL in QEMU with a SystemC stand-in (Lab 3's flow) | #13 |
| [model/](model/) | Performance, power and area model, measurements, `models.md`, `iterations.csv` | #1, #2, #3, #16, #22, #34, #36 |
| [asic/](asic/) | The ASIC estimate: Genus (NanGate45), CACTI (a submodule), 28 nm by scaling, the area-by-block figures | #27, #33, #34 |

Rules that apply here:

- Tools run from Tcl or scripts, never only from the GUI, so anyone can rebuild from a clean clone.
- Source, scripts and the committed outputs stay in this repository. What the tools generate
  (Vivado and HLS project directories, co-simulations, the ASIC flow, kernel builds) is never committed: it
  all goes in **`soc/work/`**, one git-ignored directory in the clone, and every script defaults there. Downloaded
  inputs go there too: GGUF models in `soc/work/models/`. #104's golden vectors are the exception: they sit with the
  golden models, in `soc/golden/vectors/` (git-ignored, like the A16 copies in `soc/golden/vectors-a16/`).
  Logs go in `logs/`. Keep the clone itself under `/misc/scratch/$USER/`, not in your home directory (its quota is small).
  `.gitignore` catches the usual Vivado and Vitis leftovers elsewhere as a safety net.
- Shared files here are listed in [CODEOWNERS](../CODEOWNERS) and need a teammate's review.
  Add your own new directories to it as AGENTS.md section 1 describes.

## Building and running the submitted design from a clean clone

The final submission (iteration 12, master `049589a8`) is `submission.json` as committed: the bitstream
`soc/overlay/llama_accel_v4_A16Q4_kv8_wq1024.{bit,hwh}`, the module `soc/driver/soc_accel.{ko,dtbo}` and
gen-L1nm-ow8 Q4_0 from Hugging Face. The grader builds `llama-server` from the tree and loads the committed files, so
only step 1 is needed to run it; steps 2 and 3 rebuild the committed outputs. Run everything from the repository root
on an LRC machine (Vitis HLS and Vivado 2022.2 under `/usr/local/packages/Xilinx_2022.2/`), with the clone under
`/misc/scratch/$USER/`.

1. **`llama-server`** for the board: the next section (cross-built with `ultra96_toolchain.cmake`; the HAL's `GGML_SOC_ACCEL` option is on by
   default).
2. **HLS IP and bitstream** (about an hour, in the background, log in `logs/`), as recorded in
   `overlay/llama_accel_v4_A16Q4_kv8_wq1024.build.txt`:

   ```sh
   S=$PWD/soc/work
   SOC_HLS_TCL=soc/hls/gemv_v4/A16Q4/run_hls.tcl HLS_STEPS="csynth export" HLS_OUT=$S/hls-gemv-v4-A16Q4-kv8-wq1024 \
   HLS_CFLAGS=-DSOC_GEMV_KV8=1 SOC_IP_REPO=$S/hls-gemv-v4-A16Q4-kv8-wq1024/soc_gemv/solution1/impl/ip \
   SOC_MASTER_PORTS="0 1" SOC_DIRECT_HP=1 SOC_PL_MHZ=250 SOC_NAME=llama_accel_v4_A16Q4_kv8_wq1024 \
   SOC_BUILD=$S/build-gemv_v4_A16Q4_kv8_wq1024 SOC_OVERLAY=soc/overlay soc/vivado/build.sh
   ```

   The variables are in [vivado/README.md](vivado/README.md) and `vivado/build.tcl`'s header. After a rebuild, update
   `submission.json`'s hashes as [overlay/README.md](overlay/README.md) describes and run `scripts/submit.sh --check`.
3. **Kernel module**: `soc/sw/build_fpga_drv.sh` once (it prepares the board kernel's headers), then
   `soc/driver/build.sh --install` ([driver/README.md](driver/README.md)).
4. **Load and run on the board** (ask in the team channel first: this loads a bitstream and a module). The grader's
   order, by hand as root, is in [sw/BRINGUP.md](sw/BRINGUP.md) section 4.1: `load_overlay.sh` the bitstream,
   `insmod soc_accel.ko`, apply `soc_accel.dtbo`, run, then `rmmod` and remove the overlay. Put the board in MRD mode
   with `tests/board_mode.sh` and run the grader's harness with `tests/run_bench.sh mrd <model.gguf>` (header comments
   list its environment); only an MRD run compares with a graded number.

Test levels, lowest first (PLAN.md section 8; each prints a pass or fail):

| Level | Command | Where |
| --- | --- | --- |
| Golden models and vectors | `make -C soc/golden check check-exact` ([golden/README.md](golden/README.md)) | LRC |
| HLS C simulation | `make -C soc/hls/gemv_v4/A16Q4` (`quick` for the co-simulation set) | LRC |
| HLS synthesis, co-simulation, IP export | `make -C soc/hls/gemv_v4/A16Q4 hls` | LRC |
| Implementation (timing, utilization) | step 2; the reports land in `logs/` and the `.build.txt` | LRC |
| HAL on the host | configure with `-DGGML_SOC_ACCEL=ON`, build `test-soc-accel`, `test-soc-driver`, `test-soc-engine`, run `ctest -R test-soc` (CI's `hal-host` job runs `test-soc-accel`) | LRC (`gcc-toolset-13`) |
| Accelerator on the board | `make -C soc/tests/accel ARM=1`, then `accel_board_test.sh <bit> --engine` on the board ([tests/accel/README.md](tests/accel/README.md)) | board |
| End to end | `tests/run_bench.sh mrd <model.gguf>`; `tests/v4_board.sh` runs the engine sweep and the benchmark for staged v4 bitstreams | board |

## Building llama-server and llama-cli for the board

Cross-build static aarch64 binaries with the repo's toolchain file. On the course servers the default
`cmake` is 3.3, which is too old: use `cmake3`. Run from a build directory in `soc/work/` (for example
`soc/work/llama-arm`, which `soc/sim/run_cosim.sh` looks in). This exact command was run on 2026-11-13 from commit 05bcd6783 (build 12369) and produced
both binaries (they link dynamically only libstdc++, libm, libgcc_s and libc); it was run again on 2026-11-20
from PR #111's `ed2f19607` for the v3 HAL:

```
cmake3 -DCMAKE_TOOLCHAIN_FILE=<repo>/ultra96_toolchain.cmake -DBUILD_SHARED_LIBS=OFF \
       -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF <repo>
make -j8 llama-server llama-cli
```

`llama-cli` is only defined when the server component is built, so do not pass `-DLLAMA_BUILD_SERVER=OFF`.
For a gprof build add `-DCMAKE_C_FLAGS=-pg -DCMAKE_CXX_FLAGS=-pg` and `-DLLAMA_CURL=OFF` (see
[model/baseline.md](model/baseline.md) section 5), then copy `bin/llama-cli` to the board.

Host tools on LRC (`llama-quantize`, for example) need a newer compiler than the default GCC 8.5, whose
`std::filesystem` is incomplete: `scl enable gcc-toolset-13 -- bash -c "cmake3 ... && make llama-quantize"`.
