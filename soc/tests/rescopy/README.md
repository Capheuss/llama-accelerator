# soc/tests/rescopy/

#75 step 3: what the HAL pays to copy a GEMV job's results out of the I/O buffer into ggml's `dst`
(INTERFACE.md 6.2 step 8), for today's per-vector layout and for the interleaved layout #75 tried.

```sh
make -C soc/tests/rescopy check       # host, cached source: memcpy and scalar only
make -C soc/tests/rescopy ARM=1       # bin/arm/rescopy
sudo ./rescopy_board.sh               # on the board: MRD mode, driver buffers, then --cached; no bitstream load
```

Copy methods, each checked for correct output before it is timed: `memcpy` (one per vector, today's
layout), `scalar`, `neon` (`ld2`/`ld3`/`ld4` structure loads and unzips; 5 and 7 vectors fall back to
scalar) and `two-pass` (one bulk copy into cached scratch, then the NEON de-interleave). The source is a
`/dev/soc_accel` buffer, mapped non-cacheable as the HAL reads it, or with `--cached` a heap buffer.
Shapes are model M's output (65,536 rows), gate/up (2,560) and down (896) matrices at 1 to 8 vectors.
The results are in [soc/model/rescopy.csv](../../model/rescopy.csv) (median of 9 runs).

## Results, 2026-11-16, MRD mode (CPU 0 at 300 MHz) [M]

| Model M job | GEMV time (250 MHz, HP1, m1) | `memcpy` of its results | Best interleaved copy |
| --- | ---: | ---: | ---: |
| output, 1 vector | 16.53 ms | 4.22 ms | 4.22 ms (identical layout) |
| output, 7 vectors | 17.27 ms | 31.47 ms | 41.72 ms (two-pass) |
| gate/up, 8 vectors | 0.68 ms | 1.32 ms | 1.50 ms (two-pass) |
| down, 8 vectors | 0.66 ms | 0.46 ms | 0.52 ms (two-pass) |

- **The interleaved layout loses on every shape at 2 to 8 vectors:** its best de-interleave costs 3 to 33% more than `memcpy`, against at most 73 µs saved in hardware. #75 keeps the per-vector layout (m1, coalesced writes), so INTERFACE.md does not change.
- **The read-back itself is the problem:** one core reads the non-cacheable buffer at about 58 MB/s (1.8 MB in 31.5 ms). Each load is a full DDR round trip. The same copy from cached memory takes 2.31 ms, 13.6 times faster. So reading model M's decode output takes 26% of its GEMV time, and reading prefill results takes longer than computing them. This is true of today's design (#73) too. The fix, reading results through a cacheable mapping with cache maintenance around each job, is #77, which modifies the HAL after #19 lands (#19's HAL goes to the first accelerated grader run unchanged).
