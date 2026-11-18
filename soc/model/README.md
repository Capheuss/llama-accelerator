# soc/model/

The performance, power and area model in Python (#22, PLAN.md section 9), and the
measurements that calibrate it as CSV (including `iterations.csv`, #2). Mark every number as
measured or estimated, and give the source of each measurement.

This Python is type-checked by `scripts/lint.sh`.

[models.md](models.md) lists every model submitted or tested on the accelerated path, per iteration, with pinned links and SHA-256.

## iterations.csv

One row per pass through the design loop (PLAN.md section 10.1). Add a row with the same columns:

- `iteration`: pass number from PLAN.md (0 is the CPU-only baseline), `date`: YYYY-MM-DD.
- `commit`, `model_file`, `model_sha256`: what was built and measured. Leave the accelerator
  columns (`accel_params`, `lut`, `ff`, `dsp`, `bram`, `wns_ns`) empty for CPU-only rows.
- `pred_*` columns are the model's prediction made **before** the run. `full_tok_s`, `mrd_tok_s`, `score`
  and `peak_rss_mb` are measured: copy them from the `runs.csv` row that `soc/tests/run_bench.sh`
  wrote, and put that run's JSON path in `run_json`. Never fill a measured column with an estimate.
- Use one line per row and no commas inside a cell (put prose in `notes`).
- Graded rows (iterations 0 to 5) take `mrd_tok_s` and `score` from the grader's published JSON (`run_json`, a path in
  [ECE382M-20/results](https://github.com/ECE382M-20/results)): the grader runs in MRD mode. Their `pred_mrd_tok_s`
  is the prediction made before the run (#22), often a board run of the exact submitted files.

Measure with `soc/tests/board_mode.sh full|mrd` then `soc/tests/run_bench.sh full|mrd <model>`;
`soc/tests/decode_test.sh full|mrd <model>` gives the deterministic decode check. Per-op timers: set
`GGML_OP_TIMERS=1` when running `llama-cli` or `llama-server` and read the `OPTIMER` lines on stderr. They are
printed when the process exits normally or is stopped with SIGTERM or SIGINT, not after SIGKILL. Under
`run_bench.sh` pass `--verbose`, or the harness deletes the server log that holds them.

The grader runs `llama-server -t 1 -tb 1` on one core at 300 MHz, so only an MRD-mode run (`nproc` 1) is
comparable to a graded number. A full-mode run is for the iteration loop only.

## ddr_bandwidth.csv

What the PL can read from DDR, measured on the board with #16's `ddr_reader` IP
([soc/hls/ddr_reader/](../hls/ddr_reader/README.md)) and
[soc/tests/ddr/ddr_board_test.sh](../tests/ddr/README.md), 2026-11-16, in full and MRD mode. All
rows are measured [M]. Every run placed 700 MiB through `soc_accel.ko` (6 to 12 buffers) and passed
every checksum. One row per configuration and transfer:

- `kind`: `burst` (one job of `bytes_per_port` on each active port), `stream` (all 700 MiB, one job
  per buffer, as decode reads every weight once per token) or `cpu` (CPU sequential read of a cached
  256 MiB heap buffer). `ports`: `0` (HP0), `1` (HP1), `both`, or `cpuN` for N threads.
- `bytes_total` is what the row's GB/s is computed from (10^9 bytes/s). `gbps_cycles_*` uses the IP's
  cycle counter and `pl_mhz` (the PL clock PYNQ set from the `.hwh`); `gbps_wall_*` uses the CPU's wall
  time from `AP_START` to idle. Best and median of `repeat` runs.
- `burst_beats` and `outstanding` are the build's `max_read_burst_length` and `num_read_outstanding`.
  `cpu_load` 1 means a child process copied 64 MiB back and forth on the CPU during the row.
  `cpus` and `cpu_mhz` give the board mode; `label` is the bitstream and mode.
- The first sweep's two `cpu` rows were written with `cpu_load` 1 by a since-fixed bug (the load is
  stopped before the CPU measurement); they are corrected to 0 here.

Bitstreams (both masters wired, `SOC_HP1=1`, all timing met), built from `520eb50fa` plus #16's
uncommitted sources: `ddr_b256_100` (sha256 `14fbe81b…`), `ddr_b16_150` (`3bf9a6b7…`),
`ddr_b64_150` (`99614be7…`), `ddr_b256_150` (`673378c6…`), `ddr_b256_187p5` (`374aafd0…`),
`ddr_b256_250` (`04d01bf6…`, WNS +0.409 ns), `ddr_b256_300` (`f1e9df38…`, WNS +0.368 ns). The reader
uses 4,242 LUTs, 5,495 registers, 29 BRAM tiles and no DSPs at 300 MHz. Those sources are what
`a9816a23d` committed, so rebuilding from it with `soc/hls/ddr_reader/README.md`'s command
reproduces the design and its timing; not the hashes, since a bitstream embeds its build time. The
bitstreams are test IP and are not in `soc/overlay/`.

Long reads (64 MiB per port, or the 700 MiB stream), GB/s from the cycle counter, the same in both
modes to within 0.3%:

| PL clock | HP0 alone | HP1 alone | Both | 16 B x clock |
| ---: | ---: | ---: | ---: | ---: |
| 100 MHz | 1.60 | 1.60 | 3.20 | 1.60 |
| 150 MHz | 2.40 | 2.40 | 3.46 | 2.40 |
| 187.5 MHz | 2.96 | 3.00 | 3.50 | 3.00 |
| 250 MHz | 3.56 | 3.84 | 3.79 | 4.00 |
| 300 MHz | 3.71 | 3.84 | 3.80 | 4.80 |

CPU sequential read, GB/s, the median of 5 wall-time runs (`gbps_wall_median`). The CPU has no
cycle counter here and its wall time includes the scheduler, so the median is the fair figure; the
best runs are 1 to 4% higher (1.31 to 1.32, 3.41 to 3.49 and 0.82). The PL figures above use the cycle
counter, whose best and median agree to 0.1%.

| CPU sequential read | 1 thread | 4 threads |
| --- | ---: | ---: |
| full mode, 1.2 GHz | 1.29 to 1.30 | 3.38 to 3.43 |
| MRD, one core at 300 MHz | 0.79 | |

**Conclusion (#16).** The PL's DDR read ceiling on this board is **3.84 GB/s**, 90% of the
LPDDR4-1066 x32 peak of 4.27 GB/s, and one port reaches it alone: HP1 at 250 MHz or above. Below
that, a port delivers exactly 16 bytes per PL cycle (1.60, 2.40 and 3.00 GB/s at 100, 150 and
187.5 MHz), so the clock, not the DDR, limits today's GEMV (2.37 GB/s at 150 MHz, #72). A second port
helps only while one port is below the ceiling: it doubles 100 MHz, adds 44% at 150 MHz and 17% at
187.5 MHz, and nothing at 250 MHz and above, where both together read no more than HP1 alone. HP0
is the weaker port near the ceiling (3.56 against 3.84 GB/s at 250 MHz), possibly from sharing its
DDR controller port with the DisplayPort controller, which Xorg keeps reading (not confirmed). Burst
length (16, 64 or 256 beats) changes nothing above 64 KiB, since 16 reads in flight hide the
latency. CPU load costs a lone port 4% (MRD) to 9% (full mode), and two ports 1 to 2%. The graded CPU
(one core at 300 MHz) reads 0.79 GB/s, so the PL can read 4.9 times as fast.

For the GEMV, the clock matters first and the port second. At the clocks it has run at so far the two
ports are within 1.3% (2.40 and 2.40 GB/s at 150 MHz, 2.96 and 3.00 at 187.5 MHz); the 8% gap
appears only at 250 MHz and above, so HP1 is worth moving to once the port runs that fast. A faster
clock pays at once: one port gives 3.00 GB/s at 187.5 MHz, 25% more than at 150 MHz. The GEMV IP
itself, rebuilt from `dev` at 187.5 MHz (HLS clock 5.333 ns, build `gemv_187p5`; this is the GEMV's
figure, not the reader's, which closes at +1.664 ns), meets timing at WNS +0.559 ns and passes #18's
board test bit-exact in MRD mode (#75). The full 3.84 GB/s needs the port at 250 MHz: the whole IP at
250 MHz, or the core at 187.5 MHz consuming 20.5 bytes per cycle behind a clock and width converter.
Both, and the move to HP1, are #75.
