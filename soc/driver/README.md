# soc/driver/

`soc_accel.ko` and its device tree overlay `soc_accel.dtbo` (#64): the kernel side of the
accelerator. PLAN.md section 5.4 has the design. The grader loads the bitstream, then `insmod`s
the module and applies the overlay (both named in `submission.json`'s `kernel` block), and removes
the module after the run.

| File | What |
| --- | --- |
| `soc_accel.c` | Platform driver for compatible `team2,soc-accel`. Gives one open file at a time one physically contiguous buffer from CMA (`SOC_ACCEL_IOC_ALLOC`, returns the bus address), and maps the buffer (non-cacheable) or the register window. Frees the buffer when the file and its mappings are gone. Requests no interrupt and never touches the registers |
| `soc_accel_uapi.h` | ioctl numbers, structs and `mmap` offsets, shared with the HAL |
| `soc_accel.dts` | The overlay: one node at the root, next to PYNQ's `fabric@A0000000`, register window `0xA0000000`, 64 KiB |
| `build.sh` | Cross-builds both on LRC for the board's kernel, outside the repository; checks the vermagic. `--install` copies them here for committing |
| `test_soc_accel.py` | User-space test on the board: INFO, a 700 MiB ALLOC, refusals, copy speed, physical address proof through `/dev/mem`, registers (`--regs`), CmaFree after close |
| `board_test.sh` | Three grader-order cycles: bitstream, `insmod`, overlay, test, UIO coexistence, `rmmod` refused while open, removal in both orders, nothing left behind |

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

The kernel is the same on our board and the grader's (Ultra96-PYNQ v3.0.1,
`5.15.19-xilinx-v2022.1`), so the module built here is the one we submit.
