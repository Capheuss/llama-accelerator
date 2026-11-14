# soc/

Everything for the accelerator that is not llama.cpp source: HLS, Vivado, the committed
bitstream, board software, tests, the performance model and ASIC estimates. The HAL that
calls the accelerator from llama.cpp lives in `ggml/src/ggml-cpu/soc-accel/`.
The design and its reasoning are in [PLAN.md](../project-documents/PLAN.md) (layout in section 7.1).

| Directory | Contents | Issues |
| --- | --- | --- |
| [docs/](docs/) | Accelerator interface spec (`INTERFACE.md`): registers, job descriptor, weight layout | #9 |
| [golden/](golden/) | C golden models and the register header `soc_accel_regs.h`, shared by the HLS testbenches and the HAL | #9, #10, #13 |
| [hls/](hls/) | Accelerator C++ source, testbenches, `run_hls.tcl` | #12, #16, #23, #30 |
| [vivado/](vivado/) | `build.tcl` (block design to bitstream and hwh), constraints | #7, #16, #17 |
| [overlay/](overlay/) | Committed build outputs: `llama_accel.bit`, `llama_accel.hwh` | #4, #7, #17 |
| [sw/](sw/) | Bitstream load script, bring-up driver, pinned memory helper, `BRINGUP.md` | #6, #8, #11 |
| [tests/](tests/) | On-board tests and the board mode scripts | #2, #18, #35 |
| [model/](model/) | Performance, power and area model (Python), measurement logs as CSV | #1, #2, #3, #16, #22, #34, #36 |
| [asic/](asic/) | Design Compiler scripts and reports | #27, #33, #34 |

Rules that apply here:

- Tools run from Tcl or scripts, never only from the GUI, so anyone can rebuild from a clean clone.
- Source, scripts and the committed outputs stay in this repository. What the tools generate
  (Vivado and HLS project directories, build trees) is never committed: put it under
  `/misc/scratch/$USER/soc-design/`, or anywhere under `/misc/scratch/$USER/`. Logs go in `logs/`. `.gitignore` catches the usual Vivado and Vitis leftovers as a safety net.
- Shared files here are listed in [CODEOWNERS](../CODEOWNERS) and need a teammate's review.
  Add your own new directories to it as AGENTS.md section 1 describes.

## Building llama-server and llama-cli for the board

Cross-build static aarch64 binaries with the repo's toolchain file. On the course servers the default
`cmake` is 3.3, which is too old: use `cmake3`. Run from a build directory outside the source tree
(see the rules above). This exact command was run on 2026-11-13 from commit 05bcd6783 (build 12369) and produced
both binaries (they link dynamically only libstdc++, libm, libgcc_s and libc):

```
cmake3 -DCMAKE_TOOLCHAIN_FILE=<repo>/ultra96_toolchain.cmake -DBUILD_SHARED_LIBS=OFF \
       -DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF <repo>
make -j8 llama-server llama-cli
```

`llama-cli` is only defined when the server component is built, so do not pass `-DLLAMA_BUILD_SERVER=OFF`.
For a gprof build add `-DCMAKE_C_FLAGS=-pg -DCMAKE_CXX_FLAGS=-pg` and `-DLLAMA_CURL=OFF` (see
[model/baseline.md](model/baseline.md) section 5), then copy `bin/llama-cli` to the board.
