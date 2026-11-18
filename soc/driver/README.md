# soc/driver/

`soc_accel.ko` and its device tree overlay `soc_accel.dtbo` (#64): the kernel side of the
accelerator. PLAN.md section 5.4 has the design. The grader loads the bitstream, then `insmod`s
the module and applies the overlay (both named in `submission.json`'s `kernel` block), and removes
the module after the run.

| File | What |
| --- | --- |
| `soc_accel.c` | Platform driver for compatible `team2,soc-accel`. Gives one open file at a time up to 128 physically contiguous buffers from CMA, at most 256 MB each (`SOC_ACCEL_IOC_ALLOC` returns each one's bus address and `mmap` offset), and maps them (non-cacheable, or write-back cacheable when allocated with `SOC_ACCEL_ALLOC_CACHEABLE`, #77; uapi version 3) or the register window. Frees every buffer when the file and its mappings are gone, so `rmmod` leaves nothing behind, **but never while the accelerator may still use them**: if the process mapped the registers, release reads `AP_CTRL` and keeps busy buffers until the IP is idle (removal waits up to 2 s, then leaks rather than frees). Requests no interrupt, and touches the registers only in that check |
| `soc_accel_uapi.h` | ioctl numbers, structs and `mmap` offsets, shared with the HAL |
| `soc_accel.dts` | The overlay: one node at the root, next to PYNQ's `fabric@A0000000`, register window `0xA0000000`, 64 KiB |
| `build.sh` | Cross-builds both on LRC for the board's kernel, outside the repository; checks the vermagic. `--install` copies them here for committing |
| `test_soc_accel.py` | User-space test on the board: INFO and refusals; 700 MiB placed in buffers the way the HAL will (128 MiB first, halving on failure); copy speed; physical address proof through `/dev/mem` for every buffer; registers (`--regs`); CmaFree after close |
| `board_test.sh` | Three grader-order cycles: bitstream, `insmod`, overlay, test, UIO coexistence, `rmmod` refused while open, removal in both orders, nothing left behind. Then the deferred-free paths with the `fake_busy_ms` test parameter |

Build, from the repository root (after `soc/sw/build_fpga_drv.sh` has prepared the kernel tree once):

```sh
soc/driver/build.sh               # outputs in /misc/scratch/$USER/soc-design/soc_accel/
soc/driver/build.sh --install     # also copies soc_accel.ko and soc_accel.dtbo here
```

On the board (announce first: it loads a bitstream and a module), in one directory holding these
files plus #8's `restore_overlay.sh`, `load_overlay.sh`, `ps_check.py` and `hls_macc.bit`/`.hwh`:

```sh
sudo ./board_test.sh
```

**Why several buffers and not one.** CMA fragments over a board's uptime: drivers' allocations that
cannot be moved stay scattered through it. On our board, after about five hours, 929 MB of the
1 GB region was free but the largest clean stretch was 391 MB, so a single 700 MB buffer failed
(FINAL_PROJECT_CONTEXT.md). The 0.7 GB of weights is therefore not one contiguous block. GEMV rows
are independent, so the HAL splits a matrix by rows across buffers, one job per piece.

The kernel is the same on our board and the grader's (Ultra96-PYNQ v3.0.1,
`5.15.19-xilinx-v2022.1`), so the module built here is the one we submit.
