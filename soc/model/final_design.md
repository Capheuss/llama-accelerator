# The final design: v4 A16Q4 (iteration 9), after v3 A16Q4 (#36, #34, #37, #125, #128)

**Final run: iteration 12 (#140, #38), graded 23.0 at 1,832.10 tok/s**, master `049589a8`, [`results/group-2/049589a83a94.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/049589a83a94.json). It is the final submission: Classroom 50 `main` is `049589a8` (checked from a fresh clone, 2026-12-07, where `scripts/check_submission.py --model` and `scripts/submit.sh --check` pass). It runs the one-layer gen-L1nm-ow8 (Q4_0) on iteration 9's bitstream and module with PR #132's HAL. Our two graded points on the course leaderboard's frontier are this one and **iteration 11, 32.9 at 1,455.21 tok/s** (the two-layer gen-L2nm-ow8 on the same files, master `b853d3e1`, [`results/group-2/b853d3e187d0.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/b853d3e187d0.json)); iteration 12 is the fastest passing run of any team [M]. Both meet the MRD: score above 20, decode far above 0.5 tok/s, and the accelerator's ASIC estimate 0.480 mm² and 50.9 mW at 28 nm (the same hardware in both) [M for the runs, E for the 28 nm scaling].

**Graded, iteration 9 (#125, #128, #129): 1,368.44 tok/s, score 32.9**, master `b0650782`, [`results/group-2/b06507821e8e.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/b06507821e8e.json). v4 A16Q4 with the A8 KV cache and a 1,024-beat
weight FIFO, `soc/overlay/llama_accel_v4_A16Q4_kv8_wq1024.bit` (`fbc931ee…`, `.hwh` `ddb07f0a…`), gen-L2nm-ow8 and
#119's host side (PR #124). The board run of the exact files beforehand gave `benchmark.py` 1,366.8 tok/s (mean of 3) and
score 32.9, within 0.1% of the grade; a token 571.6 us + 0.393 us x position, bit exact with the golden A8 model at positions 0 to 511.
Its ASIC estimate: **0.480 mm² and 50.9 mW at 28 nm** (`soc/asic/summary_v4_A16Q4_kv8_wq1024.md`). The MRD table
below has a column for it. **Iteration 9's build is the one to quote from now on** (`soc/overlay/README.md`, #125,
#128); the sections after the MRD table describe v3 A16Q4, the design of iterations 7 and 8, and **their area and
power are v3's, not the submitted build's**.

**Iteration 10 (#125, PR #132), graded 32.9 at 1,362.00 tok/s**, master `94ba05a3`, [`results/group-2/94ba05a31fa8.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/94ba05a31fa8.json): iteration 9's bitstream, module and model, with the HAL finding the
greedy token while it converts the engine's logits to F32, instead of scanning them again before it starts the
prefetched job for the next token. On the board in MRD mode (2026-12-07), 5 pairs alternating it on and off: `benchmark.py`
mean 1,406.9 against 1,337.4 tok/s (+5.2%), median +7.4%, score 32.9, validate 0 bad tokens [M]. The grade is 0.5% below iteration 9's and inside the fused runs' board range (1,307 to 1,456), so the gain was not seen in one graded run [M]. **Iteration 11 (#137) re-graded the same build: 32.9 at 1,455.21 tok/s**, master `b853d3e1`, [`results/group-2/b853d3e187d0.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/b853d3e187d0.json), 6.3% above iteration 9 [M]. **Iteration 12 (#140) runs the one-layer gen-L1nm-ow8 on the same build: 23.0 at 1,832.10 tok/s**, master `049589a8`, [`results/group-2/049589a83a94.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/049589a83a94.json), 1.26x iteration 11 for 9.9 points less, the fastest passing run on the course leaderboard; the board run beforehand gave 23.0 at 1,625.31 tok/s with the `llama-server` from before PR #132 [M]. The hardware is
unchanged, so the area and power below are iteration 9's.

The record #37, #27/#33/#34 and the presentation (#40) work from. Iterations 7 and 8's design is the **v3 A16Q4 core
with the whole-model engine**, 2 AXI reads in flight, running a Q4_0 model through #31's HAL; iteration 9's v4 engine
replaces it (above). Its speed and accuracy can be quoted with any model it has run: gen-L2nm-ow8 (graded, iteration 8),
tiny-lm-8M (graded, iteration 7) or accel-lm-5M (board), all below. The area and power in the v3 sections are v3's.

**Graded, iteration 8 (#119, #122): 851.48 tok/s, score 31.7**, master `02433362`, the same hardware with #119's host
side (grouped SSE chunks, an asynchronous token job overlapping the server's work, a paced poll, the norm-weight rescale)
and gen-L2nm-ow8 (`soc/model/models.md`), [`results/group-2/024333625def.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/024333625def.json).
The board run of the exact files beforehand gave 855.13 tok/s and 31.7: within 0.4%, the same score.

**Graded (#37): 295.82 tok/s, score 30.3**, iteration 7, master `9e899239` (tag `final-a16q4`), with tiny-lm-8M
fine-tuned in pure Q4_0 (#112), [`results/group-2/9e89923925ac.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/9e89923925ac.json). It is on the class Pareto front and the fastest passing run of any team;
our iteration 5 (v2, tiny-lm-8M fine-tuned Q8_0, 32.4 at 61.36 tok/s) is the next point on it. The board run of the
exact files beforehand (#116) gave 296.34 tok/s and 30.3: within 0.2%, the same score.

## Files

| Part | File | SHA-256 |
| --- | --- | --- |
| Bitstream | `soc/overlay/llama_accel_v3_A16Q4.bit` (built from `fcbb82f52` with 2 reads in flight, the source of the default since; `.build.txt` says how) | `bb17ce77270ab35d6def4114f9b8e05b29788fa237053963b0a290abf64b390b` |
| Hardware handoff | `soc/overlay/llama_accel_v3_A16Q4.hwh` | `6826773f1e4801f9861f9c93405bcfb13dcdc02383af7b1c95e42946dce7b79b` |
| Kernel module, overlay | `soc/driver/soc_accel.ko`, `soc_accel.dtbo` | `483609d2…`, `19ffaa85…` |
| Model, submission | tiny-lm-8M fine-tuned, pure Q4_0, [Tractorman/tiny-lm-8M-Q8_0-GGUF @ `ecc6eaed`](https://huggingface.co/Tractorman/tiny-lm-8M-Q8_0-GGUF/resolve/ecc6eaedce3178a4564840fd3a5e87ef7bbf5da6/tiny-lm-8M-ft-Q4_0.gguf) (#112) | `1387254ca7a3e88608c6b0d6993c0467909ba44bfcec9ac283e29f8dc6da6155` |
| Model, also run | accel-lm-5M QAT Q4_0, [Tractorman/accel-lm-5M-GGUF @ `38c65162`](https://huggingface.co/Tractorman/accel-lm-5M-GGUF/resolve/38c6516275b172e590e665e9f44d53620a8126e8/accel-lm-5M-QAT-Q4_0.gguf) (`soc/model/models.md`) | `9b2651c3749a68b75a7eaf576335e068fb9003cac18938fc4082fd55df870ee1` |
| HAL | #31, PR #111 (`issue-31-engine`, `ed2f19607`): the engine's token job from llama.cpp | |

Parameters: 250 MHz, master straight on HP1; Q4_0 x A16 GEMV, exact fixed point; up to 768 columns, 4,096 rows, 1
vector a job; the engine for width 288, FFN 768, 6 heads, up to 6 layers, context 512, vocabulary up to 4,096
(INTERFACE.md section 11); `SOC_GEMV_RD_OUTSTANDING` 2.

## Verification (PLAN.md section 8), what ran

| Level | Result |
| --- | --- |
| Golden model | the exact GEMV and the engine (`soc/golden/`), against #104's reference tensors |
| C simulation | the core's full set and every A16 vector file bit exact; the engine on all 234 tokens of #104's three prompts bit exact |
| Co-simulation | the core's five sets in RTL; the engine, whole tokens in RTL bit exact (194,526 cycles + 240 x position) |
| Post-route timing | met at 250 MHz, WNS +0.058 ns |
| On-board standalone (`accel_test`, MRD) | 1,089 GEMV jobs and 234 tokens bit exact; 3.75 GB/s; 853 us for the fastest token (`logs/board-A16Q4-ro/`) |
| HAL host tests, validate mode | PR #111: host tests pass; validate 0 bad tokens on the test Q4_0 tiny-lm-8M with this bitstream (`logs/board-A16Q4-ro/`) |
| Benchmark, MRD (`benchmark.py`) | every model in the table below |
| Graded run | Iteration 8: **851.48 tok/s, 31.7**, passed (`results/group-2/024333625def.json`); the board run of the exact files 855.13, 31.7. Iteration 7: 295.82 tok/s, 30.3 (`results/group-2/9e89923925ac.json`); the board run of the exact files 296.34, 30.3 (#116) |

## Every model we have run on our designs [M, board, MRD mode]

| Design (bitstream) | Model | Engine, time per token (fastest) | `benchmark.py` decode tok/s | Score | Source |
| --- | --- | ---: | ---: | ---: | --- |
| **A16Q4**, 2 reads (`bb17ce77`), #119's host side | **gen-L2nm-ow8** Q4_0 (`a3a55531…`, iteration 8) | 650 to 727 us (`accel_test`) | **851.48 (graded)**; 855.13 on the board | **31.7** | `results/group-2/024333625def.json`, `logs/board-A16Q4-cpu119-kv/` |
| **A16Q4**, 2 reads (`bb17ce77`, the final design) | tiny-lm-8M fine-tuned Q4_0 (`1387254c…`, iteration 7) | 1.46 ms | **295.82 (graded)**; 296.34 on the board | **30.3** | `results/group-2/9e89923925ac.json`, #116 |
| A16Q4, 2 reads (`bb17ce77`) | tiny-lm-8M fine-tuned Q4_0, an earlier test file (`feffe9cf…`) | 1,461 us | 283.0 | 30.7 | `logs/board-A16Q4-ro/` |
| A16Q4, 4 / 8 reads | the same | 1,461 / 1,461 us | 289.3 / 288.5 | 30.7 | `logs/board-A16Q4-ro/` |
| **A16Q4**, 8 reads (`e9299f5c`) | accel-lm-5M QAT Q4_0 | 852 us | **403** (405.3, 403.1, 400.0) | **100.0** | PR #111 |
| A16Q4, 2 reads (`bb17ce77`) | accel-lm-5M QAT Q4_0 | 853 us | (same engine time as 8 reads) | | `logs/board-A16Q4-ro/` |
| A16Q8 (`e577d6d7`) | tiny-lm-8M fine-tuned Q8_0 | 2,393 us | 239.9 | 32.4 | `logs/board-A16Q8/`, the tiny-lm-8M run |
| A16Q8 (`e577d6d7`) | accel-lm-5M Q8_0 | 1,396 us | | | `logs/board-A16Q8/` |
| v2 (`4c44d31e`) | tiny-lm-8M fine-tuned Q8_0 | | **61.36 (graded, iteration 5)**; 67.6 with PR #111's build | 32.4 | `iterations.csv`, PR #111 |
| v2 (`4c44d31e`) | LFM2.5-350M Q8_0 | | 6.89 (graded, iteration 4) | 51.1 | `iterations.csv` |

Every engine run above is bit exact with the golden engine in every logit and KV record.

## MRD compliance (#34)

Iteration 9's design, v4 A16Q4 with the A8 KV cache and a 1,024-beat weight FIFO (#128):

| Metric | Target | v4 A16Q4, A8 KV, 1,024-beat FIFO | Measurement or estimate | Method | Margin |
| --- | --- | --- | --- | --- | --- |
| Decode speed | ≥ 0.5 tok/s | **1,368.44 tok/s** with gen-L2nm-ow8 (graded, iteration 9); 1,366.8 on the board beforehand | measurement (graded) | the course autograder, MRD mode | about 2,700x |
| Accuracy | > 20.0 | **32.9** with gen-L2nm-ow8 (graded, iteration 9) | measurement (graded) | the course benchmark's score | +12.9 |
| Accelerator area | ≤ 0.5 mm² | **0.480 mm²** at 28 nm (1.230 mm² at 45 nm); 0.589 mm² with #125's 4,096-beat FIFO | estimate | Genus on NanGate45, CACTI for the memories and RAM-based FIFOs, 28 nm by ideal scaling (`soc/asic/`) | 4% under |
| Additional power | < 100 mW | **50.9 mW** at 28 nm (88.5 mW at 45 nm); energy per token about **30.7 uJ** at 28 nm, at the benchmark's mean position (603.8 us on the board) [E] | estimate | Genus with the SAIF of 2 real tokens of gen-L2nm-ow8 and clock gating; CACTI energies x access counts | 49% under at 28 nm |

The area margin is small: with a real node's density gain instead of ideal scaling it is 0.578 mm², and with the
logic placed at 70% utilization about 0.59 mm² [E]; v3's 0.368 had room for both. The v3 column below is from
#27's earlier flow and is a high-level comparison only (#128).

Iterations 7 and 8's design, v3 A16Q4:

| Metric | Target | A16Q4 | Measurement or estimate | Method | Margin |
| --- | --- | --- | --- | --- | --- |
| Decode speed | ≥ 0.5 tok/s | **851.48 tok/s** with gen-L2nm-ow8 (graded, iteration 8); 295.82 with tiny-lm-8M Q4_0 (graded, iteration 7); 403 with accel-lm-5M (board) | measurement (graded) | the course autograder, MRD mode | about 1,700x |
| Accuracy | > 20.0 | **31.7** with gen-L2nm-ow8 (graded, iteration 8); 30.3 with tiny-lm-8M Q4_0 (graded, iteration 7); 100.0 with accel-lm-5M (board) | measurement (graded) | the course benchmark's score | +11.7 |
| Accelerator area | ≤ 0.5 mm² | **0.368 mm²** at 28 nm (0.943 mm² at 45 nm) | estimate | Genus on NanGate45 (FreePDK45), CACTI for the memories, 28 nm by ideal scaling (`soc/asic/`) | 26% under |
| Additional power | < 100 mW | **72.6 mW** at 45 nm (42.2 mW at 28 nm, scaled) | estimate | Genus with the switching activity of real tokens (SAIF, 99.99% of flip-flops) and clock gating; CACTI energies x access counts for the memories | 27% under at 45 nm |

**Area and power are estimates of the design**, which is what the MRD asks for: synthesis and memory models at 45 nm,
and 28 nm by stated scaling (`soc/asic/README.md`). The model does not move them meaningfully. The area is the hardware's,
the same for any model. The power is measured over real tokens of accel-lm-5M (the activity the SAIF records), and any
model the engine runs keeps the same hardware busy the same way, the GEMV streaming weights most of each token, so the
average power stays about the same. What scales with the model is the **energy per token**: 58.1 uJ at 45 nm (33.8 uJ at
28 nm, scaled) for accel-lm-5M's 3 layers; for tiny-lm-8M's 6 layers, by its time per token (1,461 against 852 us),
about 100 uJ at 45 nm [E].

The area and power are the accelerator's alone: its logic and its on-chip memories. DDR is outside them: the weights, the
KV cache and the logits live in the board's external LPDDR4 (the driver's CMA buffers are part of it), so no DDR area,
and no DDR or bus energy for the weight stream and the KV cache's traffic.

## Area (#34)

From `soc/asic/summary_A16Q4.md` and its diagrams; method in `soc/asic/README.md`.

| | 45 nm | 28 nm (ideal) | 28 nm (a real node's gain) |
| --- | ---: | ---: | ---: |
| Logic, standard cells (the ROMs built as logic included) | 0.579 mm² | 0.226 mm² | |
| Memories, CACTI (scratchpads, AXI burst buffers) | 0.365 mm² | 0.142 mm² | |
| **Cell area** | **0.943 mm²** | **0.368 mm²** | 0.447 mm² |
| Placed, logic at 70% utilization | 1.192 mm² | **0.465 mm²** | |

By IP block at 28 nm: the engine (its logic and scratchpad) 51%, the AXI interface (the master and its burst
buffers) 18%, the GEMV core 16%, the ROM tables 16%.

**Area against the main parameters** [M where measured]:

| Parameter | Effect | Data |
| --- | --- | --- |
| AXI reads in flight (`SOC_GEMV_RD_OUTSTANDING`) | the read buffer is reads x 256 beats x 130 bits | 2 / 4 / 8: 0.389 / 0.407 / 0.443 mm² at 28 nm before clock gating [M]; same bandwidth on the board |
| Columns (`SOC_V3_MAX_COLS`, 768) and vectors (`SOC_V3_MAX_VECS`, 1) | the GEMV activation buffer is cols x 16 bits x vectors (12 Kbit) | 0.007 mm² at 28 nm with the result buffer: small at one vector [M] |
| Weight format | Q4_0's dot product is LUT adder trees; Q8_0's 16 int8 x int16 products a beat | A16Q8 is 0.369 mm² at 28 nm against A16Q4's 0.368 [M] |
| Context (512) and heads (6) | the attention buffers are context x heads words | 0.041 mm² at 28 nm [M]; halving the context about halves them |
| The engine's tables | RoPE, sigmoid, exp2 ROMs | 0.058 mm² at 28 nm as logic [M]; RoPE, 0.043 of it, could be computed instead |
