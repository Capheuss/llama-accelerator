# soc/tests/ddr/

#16's DDR read test: runs the [ddr_reader](../../hls/ddr_reader/README.md) IP on the board through
`soc_accel.ko` (#64), checks every checksum, and measures read bandwidth.

```sh
make -C soc/tests/ddr check        # host: the HLS kernel in C simulation over an emulated DDR, then a
                                   # planted 16-byte address skew that must fail every checksum
make -C soc/tests/ddr ARM=1        # bin/arm/ddr_test for the board
sudo ./ddr_board_test.sh <ddr_reader.bit> [--load] [--cpu] [--repeat N] [--mb 700]   # on the board
```

`ddr_test` places `--mb` MiB (default 700) the way the HAL will: buffers of up to `--chunk` MiB
(default 128), halved on failure down to 4 MiB, since CMA fragments (PLAN.md section 5.4). It fills
them with a word pattern unique to each bus address, then:

1. **Checksums:** 1 MiB at the start, middle and end of every buffer, on each port; lengths that are
   not a multiple of the burst (1, 3, 255, 257, 4,097 and 65,537 beats) across 4 KB boundaries on both
   ports at once; every buffer whole on each port, and split over both. Expected values come from
   per-page sums kept during the fill, so the CPU never reads the uncached buffers back.
2. **Bandwidth:** 4 KiB to 64 MiB per port on port 0, port 1 and both at once; and a stream of
   the whole allocation, one job per buffer, on one port and split over both (decode reads every
   weight once per token). GB/s (10^9 bytes/s) from the IP's cycle counter and the PL clock, and
   from wall time; best and median of `--repeat` runs (default 5).
3. `--load`: the same while a child process copies 64 MiB back and forth on the CPU.
4. `--cpu`: CPU sequential read of a cached 256 MiB heap buffer with 1 thread and every online CPU.

Each result row is appended to `--csv` (the board script uses `ddr_bandwidth.csv`), with the PL
clock, burst length, outstanding reads, CPU load, CPU count and clock, and a label (bitstream
and board mode). `ddr_board_test.sh` runs it in the grader's order: bitstream with PYNQ, which sets
the PL clock from the `.hwh`, then `ps_check.py` (clocks and HP port widths against the `.hwh`),
`insmod`, overlay, test; it always ends by removing the module and overlay and reloading
`hls_macc`. It refuses to start while `soc_accel` is loaded or a llama or qemu process runs.
