# soc/tests/accel/

Standalone on-board test of the GEMV accelerator against the golden model (#18). It runs jobs without
llama.cpp, so a hardware or interface fault shows up here apart from a HAL fault. Every result is
compared bit for bit with `soc_gemv_hw_job()` ([soc/golden/](../../golden/)), the reference for the
hardware's summation order (INTERFACE.md section 8).

| File | Contents |
| --- | --- |
| `accel_test.c` | The test: probe, error codes and their order, every model shape, edge cases, vector files, back-to-back jobs |
| `accel_dev.h` | Device layer: buffers, registers, barrier |
| `accel_dev_board.c` | Board backend: buffers and the register window through `soc_accel.ko` (#64) |
| `accel_dev_stub.cpp` | Host backend: the HLS kernel ([soc/hls/gemv/](../../hls/gemv/)) in C simulation over an emulated DDR, so the test itself is checked on LRC |
| `accel_board_test.sh` | Board run in the grader's order: bitstream, `insmod`, overlay, test, then back to the idle design |
| `Makefile` | `make check` (host, stub), `make ARM=1` (board binary) |

## What it checks

- **Probe** (`ROWS = 0`): `HW_VERSION` and each `HW_CAPS` field against `soc_accel_regs.h`. A mismatch
  stops the run: wrong bitstream.
- **Errors:** every `AP_RETURN` code, the order 1, 2, 3, 6, 4, 5 between them, and the probe's missing
  range check. An error job must write nothing, and the next job must pass.
- **Shapes:** every matrix of the baseline (Qwen2.5-0.5B), model M (MNN-Pocket-0.3B) and TinyStories at
  its real row count, with 1 vector and with the most `soc_accel_job_fits()` allows (8, or 7 and 1 for
  the output matrices). `--quick` caps rows at 4,096. Also every vector count at 37 rows (not a multiple
  of 4), 32 and 5,120 columns, int8 -128.
- **Edge cases** (Lab 2): extreme and subnormal scale pairs against extreme values, alone and as the
  vectors of one job; every FP16 subnormal as a weight scale.
- **Vector files** (`--vectors DIR`): real-model rows from `soc/golden/dump_vectors.py`.
- **Back-to-back:** 500 random jobs (50 with `--quick`), each checked.

Each job also checks that nothing outside the result arrays changed: the activations, 64 guard bytes
after the arrays, and the first and last 16 bytes of the weight span. Weights sit at a random 16-byte
aligned offset in a weight buffer of up to 160 MB; activations and results share the I/O buffer
(INTERFACE.md section 4.2). The wall time of each job, from the `AP_START` write to `AP_CTRL` reading
finished, is printed with the weight read rate; the IP has no cycle counter. `--repeat N` runs each job
N times and keeps the fastest. A job past its timeout (`soc_accel_timeout_ns`) stops the run, since
the IP is then still busy.

## Running

On LRC, against the kernel in C simulation (about 20 s):

```sh
make -C soc/tests/accel check VECTORS=/misc/scratch/$USER/soc-vectors
```

On the board (announce first: it loads a bitstream and a module). Build the binary on LRC, then copy
into one directory on the board: `accel_test`, `accel_board_test.sh`, the design's `.bit` and `.hwh`,
`soc/driver/soc_accel.ko` and `soc_accel.dtbo`, and from `soc/sw/` `load_overlay.sh`,
`restore_overlay.sh` and `ps_check.py`, with `soc/overlay/hls_macc.bit` and `.hwh`:

```sh
make -C soc/tests/accel ARM=1                            # soc/tests/accel/bin/arm/accel_test
sudo ./accel_board_test.sh llama_accel.bit --repeat 3    # on the board
```

The script refuses to start while `soc_accel` is loaded or a llama or qemu process runs, and it always
ends with the module and overlay removed and the idle `hls_macc` design loaded. Its log,
`accel_board_test-<time>.log`, holds the hashes, the PL clock and the test output.

## Results

Board runs 2026-11-15 [M], MRD mode (CPU 0 only, 300 MHz), `accel_test --repeat 3 --vectors`
with the 24 files of `soc/golden/dump_vectors.py`. Kernel at `c87e4cfbb` (#49), built with
`soc/vivado/build.sh`. Logs `/misc/scratch/akm4397/logs/issue18-board/`.

| Bitstream | PL clock | Timing | sha256 | Jobs | Result |
| --- | --- | --- | --- | ---: | --- |
| `build-49v` | 100 MHz | WNS +2.586 ns | `19e85dd0...` | 618 | all bit exact, nothing written outside the results |
| `build-49-150` (HLS at 6.667 ns) | 150 MHz | WNS +1.470 ns, WHS +0.009 ns | `5be9f555...` | 618 | all bit exact, nothing written outside the results |

Both: every error code and the order between them as specified, and the next job passes after each
error. 239 DSPs at both clocks; 18,346 LUTs at 150 MHz.

Wall time per job (fastest of 3), from the `AP_START` write to `AP_CTRL` reading finished:

| Matrix | rows x cols | vecs | 100 MHz | 150 MHz | Weight read at 150 MHz |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline q/o | 896 x 896 | 1 | 540.8 us | 366.4 us | 2.35 GB/s |
| Baseline q/o | 896 x 896 | 8 | 545.5 us | 389.2 us | 2.21 GB/s |
| Baseline gate/up | 4,864 x 896 | 1 | 2,922 us | 1,984 us | 2.35 GB/s |
| Baseline gate/up | 4,864 x 896 | 8 | 2,927 us | 2,078 us | 2.25 GB/s |
| Baseline down | 896 x 4,864 | 1 | 2,900 us | 1,940 us | 2.39 GB/s |
| Baseline output | 151,936 x 896 | 1 | 91.2 ms | 62.0 ms | 2.35 GB/s |
| Model M gate/up | 2,560 x 896 | 1 | 1,540 us | 1,045 us | 2.35 GB/s |
| Model M output | 65,536 x 896 | 1 | 39.3 ms | 26.7 ms | 2.35 GB/s |
| Model M output | 65,536 x 896 | 7 | 39.3 ms | 28.9 ms | 2.18 GB/s |
| TinyStories output | 2,048 x 64 | 8 | 500 us | 364 us | 0.29 GB/s |

At 100 MHz every large job reads 1.59 to 1.60 GB/s, the 16 bytes per cycle of the one 128-bit port:
DDR keeps up, and 8 vectors cost under 1% more than one. At 150 MHz single-vector jobs read 2.35 to
2.39 GB/s, 98% of the port's 2.4 GB/s, and 8 vectors now cost 2 to 6% more; where that comes from
(the activation load, or DDR read latency once the port runs faster) is for #16 to measure. 64-column
jobs with many vectors are limited by the shared combine tree (soc/hls/gemv/README.md), as expected.
