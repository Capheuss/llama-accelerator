# soc/overlay/

The committed hardware builds. **`submission.json` points at `llama_accel_v4_A16Q4_kv8_wq1024.bit` and `.hwh`**
(iteration 9, #125 and #128; its paragraph at the end); the rest is the history of what it pointed at before. Each design commits:

- `<name>.bit`: the bitstream
- `<name>.hwh`: its hardware handoff (same basename, required by the schema)
- `<name>.build.txt`: its build record

The register header is not here: it is `../golden/soc_accel_regs.h` (#9).

**Now committed:** `llama_accel.bit` and `llama_accel.hwh` with `llama_accel.build.txt` (#17): the
GEMV accelerator of [../hls/gemv/](../hls/gemv/) (#12) at 150 MHz, which `submission.json` pointed at first.
Built from a clean clone in one command, from the repository root:

```sh
SOC_PL_MHZ=150 SOC_HLS_TCL=soc/hls/gemv/run_hls.tcl \
    SOC_IP_REPO=soc/work/hls-gemv/soc_gemv/solution1/impl/ip soc/vivado/build.sh --fg
```

`run_hls.tcl` defaults to the matching 6.667 ns clock, and `build.tcl` copies the three files here
only if timing is met. The board test of #18 ([../tests/accel/](../tests/accel/)) passed on this
design; `llama_accel.build.txt` and the PR that committed it have the timing and the hashes. Until the
HAL drives it (#19), llama.cpp runs on the CPU and the bitstream sits loaded and idle.

**Also committed:** `hls_macc.bit` and `hls_macc.hwh`, the course tutorial's MAC demo (#5, #6),
built by `../hls/hls_macc/run_hls.tcl` and the tutorial-specific `soc/vivado/hls_macc_bd.tcl` as of
commit `9cd447d4f` (WNS +6.256 ns; `.bit` sha256 `1d376cb9...2d19`). That script is retired: `../vivado/build.tcl`
builds the same design, minus the unused `M_AXI_HPM1_FPD` (#7). It was the bitstream of the
CPU-only submission. It stays as the idle design that `../sw/restore_overlay.sh` and the board tests
load after a run.

These are build outputs, committed because the grader needs them. Replace them only with the
output of `../vivado/build.tcl` from a committed source state, and commit its `<name>.build.txt`
with them: it records the commit, whether the tree was clean, the timing and both hashes. Quote it
in the PR. A `build.txt` saying the tree had uncommitted changes is not a committed source state.

## Updating submission.json

After every bitstream rebuild, from the repository root:

```sh
python3 scripts/make_submission.py      # rehash the .bit and .hwh named in submission.json
python3 scripts/check_submission.py     # schema rules, files present and tracked, hashes match
```

The first time, or to change the model, name everything explicitly:

```sh
python3 scripts/make_submission.py --bit soc/overlay/llama_accel.bit \
    --model-url <direct https URL ending in .gguf> [--model-sha256 <sha256>]
python3 scripts/check_submission.py --model   # also downloads the model and checks its hash
```

If the design needs a kernel module, commit the `.ko` and its device tree overlay `.dtbo` too, and
name both once (the grader `insmod`s the module, then applies the overlay):

```sh
python3 scripts/make_submission.py --ko <path>.ko --dtbo <path>.dtbo   # later reruns rehash them
python3 scripts/make_submission.py --no-kernel                         # drop the kernel block
```

Without `--model-sha256` the generator downloads the model to hash it. Pin Hugging Face URLs to
a commit (`/resolve/<commit>/`, not `/resolve/main/`) so a re-upload cannot change the file.

`llama_accel_v2.bit`, `.hwh` and `.build.txt` are GEMV v2 (#75, `soc/hls/gemv_v2/`): 250 MHz, its master
straight on HP1. `submission.json` does not point at them; the graded run uses v1 until v2 ships with
the cacheable result read-back (#77). They are named apart from v1 so the two never collide.
Rebuild with the command in `soc/hls/gemv_v2/README.md`.

`llama_accel_v3_A16Q4.bit`, `.hwh` and `.build.txt` are v3's A16Q4 design (#81, `soc/hls/gemv_v3/A16Q4/`)
**with the whole-model engine** (`soc/hls/gemv_v3/engine/`): Q4_0 x A16 GEMV, exact fixed point, the
standalone GEMV job and the token job (INTERFACE.md 11.5) on one GEMV datapath, purpose-built for
accel-lm-5M and tiny-lm-8M, 250 MHz with its master straight on HP1, **2 AXI reads in flight** (#27). Built from
`fcbb82f52` (clean tree) with `HLS_CFLAGS=-DSOC_GEMV_RD_OUTSTANDING=2`, the source of the default since: WNS +0.058
ns; 35,889 LUTs (50.9%), 129 DSPs (35.8%), 47 BRAM tiles (21.8%). Against the previous build (`f8491a311`, 8 reads
in flight, WNS +0.003 ns, 52.5 BRAM tiles), the same bandwidth and engine time on the board, in MRD mode on
2026-11-20 (`logs/board-A16Q4-ro/`): 3.75 GB/s on 4,096 x 768 for 2, 4 and 8; accel-lm-5M 853.0, 852.7 and 851.7
us for the fastest token; tiny-lm-8M (the test Q4_0 file) through PR #111's HAL, `benchmark.py` 283.0, 289.3 and
288.5 tok/s, score 30.7. The earlier figures below are `f8491a311`'s. On the board in MRD mode
(2026-11-19, `logs/board-A16Q4-pipe/`): `accel_test --core A16Q4`, 1,089 GEMV jobs bit exact, and `--engine`
on every token of #104's three prompts (234) bit exact with the golden model in every logit and KV record.
The engine's element loops and attention run at one element or beat per cycle: a token takes **852 us +
about 1.0 us per cached position, about 1,150 tokens/s from the engine alone** (`--repeat-token` or
`--settle-us`; see `soc/tests/accel/README.md` for why a plain run reads up to 0.7 ms high). Earlier builds:
`0d6ca7cd6` 1.70 ms + 0.36 us, the first working engine `eaae16620` 1.68 ms + 59 us. `submission.json` does not point at it: there is no v3 HAL yet (#31). Rebuild with the command in `soc/hls/gemv_v3/A16Q4/README.md`.

`llama_accel_v3_A16Q8.bit`, `.hwh` and `.build.txt` are v3's A16Q8 design (#81, `soc/hls/gemv_v3/A16Q8/`)
with the same engine: Q8_0 x A16 GEMV, exact fixed point, 250 MHz with its master straight on HP1. Built
from `2f5c47fee` (clean tree): WNS +0.026 ns, WHS +0.017 ns; 34,591 LUTs (49.0%), 143 DSPs (39.7%), 52.5 BRAM
tiles (24.3%), with 8 AXI reads in flight (the default was 8 then; it is 2 since #27, so a rebuild of A16Q8 will
differ). On the board in MRD mode (2026-11-19, `logs/board-A16Q8/`): `accel_test --core A16Q8`, 1,089
GEMV jobs bit exact (the 132 Q8_0 x A16 vector files included; 3.79 GB/s on 4,096 x 768), and `--engine`
with accel-lm-5M Q8_0 on every token of #104's three prompts (234) bit exact in every logit and KV record:
a token takes **1,396 us + 1.0 us per cached position, about 690 tokens/s from the engine alone**
(`--settle-us 20000`, cross-checked with `--repeat-token 3`). No HAL yet (#31). Rebuild with the command in
`soc/hls/gemv_v3/A16Q8/README.md`.

`llama_accel_v4_A16Q4_kv8.bit`, `.hwh` and `.build.txt` are v4's A16Q4 design with the A8 KV cache (#125,
`soc/hls/gemv_v4/A16Q4/` with `HLS_CFLAGS=-DSOC_GEMV_KV8=1`): v3's A16Q4 core and the v4 engine, whose weight
reader has its own AXI master (`m_axi_gmem` on HP0, `m_axi_gmemw` on HP1, both direct; `SOC_MASTER_PORTS="0 1"
SOC_DIRECT_HP=1`), and the KV cache in A8 (`HW_CAPS 0x00180126`, KV8). Built by `build.tcl` from `2028c6b31`
(clean tree), 250 MHz: WNS +0.003 ns, WHS +0.010 ns; 55,891 LUTs (79.2%), 42,000 registers, 192 DSPs (53.3%),
57.5 BRAM tiles (26.6%); bit sha256 `6231b046…`. On the board in MRD mode (2026-12-01) with gen-L2nm-ow8:
`accel_test --engine` on positions 0 to 511 bit exact with the golden A8 model in every logit and KV record, each
job three times; validate 0 bad tokens; `benchmark.py` 1,376.94, 1,383.94 and 1,372.67 tok/s (mean 1,377.9, v3
1,220.73), score 32.9. A token takes **563.3 us + 0.397 us x position**. The A16 KV build of the same source
(1,331.0 tok/s) needs a re-placement to meet timing, so it is not committed here (`soc/hls/gemv_v4/engine/README.md`).
It was submitted first for iteration 9, then replaced by the 1,024-beat build below. Rebuild with the command in
`soc/hls/gemv_v4/A16Q4/README.md` and `-DSOC_GEMV_WQ_DEPTH=4096`.

`llama_accel_v4_A16Q4_kv8_wq1024.bit`, `.hwh` and `.build.txt` are the same design with a 1,024-beat weight FIFO
(#128, `HLS_CFLAGS="-DSOC_GEMV_KV8=1 -DSOC_GEMV_WQ_DEPTH=1024"`, the default depth since), so that its ASIC estimate
fits the MRD's 0.5 mm² (0.480 mm² at 28 nm, against 0.589 with 4,096 beats). Built by `build.tcl` from `c58f7a25b`
(clean tree), 250 MHz: WNS +0.083 ns, WHS +0.009 ns; 56,004 LUTs (79.4%), 42,148 registers, 192 DSPs (53.3%), 47
BRAM tiles (21.8%); bit sha256 `fbc931ee…`. On the board in MRD mode (2026-12-01) with gen-L2nm-ow8 and iteration 9's
files (`llama-server` cross-built from `3d62b332c`): `accel_test --engine` on positions 0 to 511 bit exact with the
golden A8 model, validate 0 bad tokens, `benchmark.py` 1,373.56, 1,357.68 and 1,369.18 tok/s (mean 1,366.8; the
4,096-beat build 1,380.3 in the same session), score 32.9. A token takes **571.6 us + 0.393 us x position**.
**`submission.json` points at it** (iteration 9, with #119's host side of PR #124 and gen-L2nm-ow8): **graded 32.9 at
1,368.44 tok/s** (master `b0650782`). Iteration 10 submits the same files with PR #132's HAL, which finds the greedy
token while it converts the logits (board, MRD: 1,406.9 against 1,337.4 tok/s with it off, mean of 5 pairs, score 32.9); graded 32.9 at 1,362.00 tok/s (master `94ba05a3`), and re-graded unchanged as iteration 11 at **32.9, 1,455.21 tok/s** (master `b853d3e1`). Iteration 12 runs the one-layer gen-L1nm-ow8 on the same files: **23.0, 1,832.10 tok/s** (master `049589a8`).
