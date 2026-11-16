# soc/hls/gemv_v2/

GEMV accelerator v2 (#75): [v1](../gemv/README.md)'s core with one change, coalesced result writes,
built to run at **250 MHz with its master wired straight to HP1**. Self-contained: v1 in `soc/hls/gemv/`
is untouched, and #73's bitstream (v1, 150 MHz) is what `submission.json` points at until v2's turn.

## What changes from v1

Only `write_results` in [soc_gemv.cpp](soc_gemv.cpp), plus the depth of the FIFO in front of it:

| | v1 | v2 |
| --- | --- | --- |
| Result writer | one beat into each vector's array every 4 rows: a single-beat write each, scattered megabytes apart when `vecs` > 1 | `SOC_GEMV_CR_BEATS` (64) beats, 256 rows, of every vector collected on chip, then one burst per vector |
| `res_s` depth | 64 | `NVEC * SOC_GEMV_CR_BEATS` (512), so the upstream stages keep running during a flush |
| HLS clock, PL clock, port | 6.667 ns, 150 MHz, HP0 through a SmartConnect | 4 ns, 250 MHz, HP1 direct (`SOC_MASTER_PORTS=1 SOC_DIRECT_HP=1`) |
| IP version | `ece382m:soc:soc_gemv:1.0` | `ece382m:soc:soc_gemv:2.0` |

Everything else is identical to v1: reader, scale decode, MAC, combine, and the job checks. So is the
interface: the top-level signature (and so the register map, which `check_regs.c` checks against
`soc_accel_regs.h` after every synthesis), `HW_VERSION`, `HW_CAPS` and the result layout. The HAL and
`soc/tests/accel/` drive v1 and v2 the same way.

Why: #16 measured the DDR ceiling at 3.84 GB/s, reached by HP1 alone at 250 MHz. On the board, v1's
writes, not its reads, limited it above 187.5 MHz. At 250 MHz, v1 reached 3.39 GB/s with one vector and
59 to 89% of that with several. More reads in flight changed nothing. An interleaved result layout was
0.1 to 1% faster in hardware but cost the HAL more to reorder than it saved, so the layout stays (#75).

## Running

```sh
make -C soc/hls/gemv_v2                    # C simulation (g++, Vitis HLS headers), full job set
make -C soc/hls/gemv_v2 hls                # Vitis HLS: csim, synthesis, co-simulation, IP export
make -C soc/tests/accel check GEMV=$PWD/soc/hls/gemv_v2   # #18's host check against v2
```

The bitstream (`soc/overlay/gemv_v2.*`), from a clean tree:

```sh
S=/misc/scratch/$USER/soc-design
SOC_HLS_TCL=soc/hls/gemv_v2/run_hls.tcl HLS_STEPS="csynth export" HLS_OUT=$S/hls-gemv_v2 \
SOC_IP_REPO=$S/hls-gemv_v2/soc_gemv/solution1/impl/ip SOC_MASTER_PORTS=1 SOC_DIRECT_HP=1 SOC_PL_MHZ=250 \
SOC_NAME=gemv_v2 SOC_BUILD=$S/build-gemv_v2 SOC_OVERLAY=soc/overlay soc/vivado/build.sh
```

The name `gemv_v2` keeps it apart from v1's `llama_accel.*`, the file the graded run uses.

## Results

On the board in MRD mode, #18's case list, bit-exact; every job of every #75 variant is in
[soc/model/gemv_v2_jobs.csv](../../model/gemv_v2_jobs.csv). Model M:

| Job | v1, 150 MHz, HP0 (#73) | v2, 250 MHz, HP1 direct |
| --- | ---: | ---: |
| output, 1 vector | 26.72 ms (2.35 GB/s) | 16.53 ms (3.81 GB/s) |
| output, 7 vectors | 29.19 ms (2.15 GB/s) | 17.27 ms (3.64 GB/s) |
| gate/up, 8 vectors | 1,098 µs (2.24 GB/s) | 683 µs (3.60 GB/s) |
| down, 8 vectors | 1,050 µs (2.32 GB/s) | 658 µs (3.70 GB/s) |

3.81 GB/s is 99% of #16's ceiling. Multi-vector jobs reach 95 to 98% of single-vector throughput.
Post-route: 22,522 LUTs (32%), 239 DSPs (66%), 26 BRAM tiles; WNS +0.090 ns at 250 MHz, a thin margin
that any change to the core should recheck.
