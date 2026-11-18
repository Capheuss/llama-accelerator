# soc/tests/rescopy/

#75 step 3: what the HAL pays to copy a GEMV job's results out of the I/O buffer into ggml's `dst`
(INTERFACE.md 6.2 step 8), for today's per-vector layout and for the interleaved layout #75 tried.

```sh
make -C soc/tests/rescopy check       # host, cached source: memcpy and scalar only
make -C soc/tests/rescopy ARM=1       # bin/arm/rescopy
sudo ./rescopy_board.sh               # on the board: MRD mode, driver buffers (non-cacheable, then --civac), then --cached; no bitstream load
```

Copy methods, each checked for correct output before it is timed: `memcpy` (one per vector, today's
layout), `scalar`, `neon` (`ld2`/`ld3`/`ld4` structure loads and unzips; 5 and 7 vectors fall back to
scalar) and `two-pass` (one bulk copy into cached scratch, then the NEON de-interleave). The source is a
`/dev/soc_accel` buffer, mapped non-cacheable as #19's HAL read it, or with `--civac` mapped cacheable
(`SOC_ACCEL_ALLOC_CACHEABLE`, #77) as the HAL now reads it, or with `--cached` a heap buffer. `civac+memcpy`
is #77's per-job cost: `DC CIVAC` over the result area after the job (INTERFACE.md 6.3), then `memcpy`;
`civac` times that pass alone.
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

## Results, 2026-11-18, #77: cacheable result buffer, MRD mode (CPU 0 at 300 MHz) [M]

`rescopy_board.sh` with `soc_accel.ko` `483609d2`, rescopy `f925f4bc`. Rows labelled `#77` in
[soc/model/rescopy.csv](../../model/rescopy.csv) (median of 9 runs). `civac+memcpy` from the cacheable
buffer is what the HAL now pays per job: one `DC CIVAC` pass over the result area, then `memcpy` from DDR.

| Model M job | Non-cacheable `memcpy` | Cacheable, `civac+memcpy` | Speedup | `DC CIVAC` alone |
| --- | ---: | ---: | ---: | ---: |
| output, 1 vector (decode) | 4.219 ms | 0.322 ms | 13.1x | 0.069 ms |
| output, 7 vectors (prefill) | 31.605 ms | 2.868 ms | 11.0x | 0.482 ms |
| gate/up, 8 vectors | 1.315 ms | 0.099 ms | 13.2x | 0.022 ms |
| down, 8 vectors | 0.462 ms | 0.036 ms | 12.9x | 0.008 ms |

- #77's bar is 5x on model M's output at 1 and 7 vectors. It reads 13.1x and 11.0x.
- EL0 `DC CIVAC` runs natively (A53 r0p4, no trap): about 17 ns per 64-byte line, 17 to 22% of the
  cacheable copy. The ACP fallback #77 mentions would save at most that share, so it isn't needed.
- The cacheable buffer through `DC CIVAC` matches a malloc buffer (`cached` rows) to within 2%.
