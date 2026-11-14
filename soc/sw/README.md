# soc/sw/

Board-side software that is not part of llama.cpp: the run-time bitstream load and unload
script with the PS configuration check (#8), the tutorial-style driver used for bring-up (#6),
the huge-page pinned memory helper `pinned_mem.c/.h` and its on-board test (#11), and a device
tree overlay if one turns out to be needed. `BRINGUP.md` records the working board steps and
findings (#6, #8, #11).

`soc_diag.c` (#5) is linked into `llama-server` when CMake option `LLAMA_SOC_DIAG` is ON, and
writes a read-only start-up report to stderr and `soc_diag.txt` next to the binary: user and
capabilities, the command lines of the server and its parents, CPUs and clocks, memory, CMA,
huge pages, `/dev/mem` access and the FPGA manager state. It tells us how the grader runs us.
`SOC_DIAG=0` turns it off at run time. Test: `soc/sw/test_soc_diag.sh`. The option defaults OFF
since the grader's report came back (2026-11-13, FINAL_PROJECT_CONTEXT.md), so graded builds no
longer include it. Turn it on with `-DLLAMA_SOC_DIAG=ON` only for a deliberate diagnostic
submission, and ask the staff for the file afterwards: the grader does not publish it. A build
directory configured before this change keeps `LLAMA_SOC_DIAG=ON` in its `CMakeCache.txt`:
reconfigure it with `-DLLAMA_SOC_DIAG=OFF`, or configure a fresh one. The grader configures a fresh
clone for each job.
The commit it reports is the one at CMake configure time.

`hls_macc_load_test.sh` (#5, #6) loads `soc/overlay/hls_macc.bit` with PYNQ (as root) and runs
five multiply-accumulates through the IP's registers. It loads a bitstream, so announce it first.

`build_fpga_drv.sh` (#6) cross-builds the tutorial driver `fpga_drv.ko` on LRC for the board's
kernel, and `hls_macc_driver_test.sh` runs it with the tutorial's `example` on the board, through
PYNQ's device-tree node for the PL. Both are described in `BRINGUP.md` section 2.

`load_overlay.sh <bit>` (#8) loads a bitstream with its `.hwh` the way the grader does (PYNQ
`Overlay`) and runs `ps_check.py`, which compares the PL clocks and AXI port widths in the PS
registers with what the `.hwh` expects. `restore_overlay.sh` puts the idle `hls_macc` design
back. Host test: `python3 soc/sw/test_ps_check.py`. All in `BRINGUP.md` section 3.

Anything run on the shared board that loads a bitstream, inserts a module or changes CPU mode
needs a heads-up in the team channel first (AGENTS.md section 4).
