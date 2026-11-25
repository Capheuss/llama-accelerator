# The final design: A16Q4 with accel-lm-5M QAT Q4_0 (#36, #34)

The record #37, #27/#33/#34 and the presentation (#40) work from. The final design is the **v3 A16Q4 core with the
whole-model engine**, 2 AXI reads in flight, running accel-lm-5M quantization-aware Q4_0 through #31's HAL. It is
board-tested; it has **not yet been submitted** (the graded best point is still iteration 5, `5fc07754`: v2 with
tiny-lm-8M fine-tuned Q8_0, 61.36 tok/s, 32.4). Its expected graded result is the board result below, in MRD mode,
as the grader runs it. **The submission will run tiny-lm-8M in pure Q4_0** (a team decision, #112), not
accel-lm-5M: `submission.json` names this bitstream and the driver, and its model is a placeholder until #112 publishes
that model (`scripts/check_submission.py` fails on it until then, by design). It also needs #31's HAL (PR #111) merged
with it: without that HAL a v3 bitstream is absent to llama.cpp and every token runs on the CPU.

## Files

| Part | File | SHA-256 |
| --- | --- | --- |
| Bitstream | `soc/overlay/llama_accel_v3_A16Q4.bit` (built from `fcbb82f52` with 2 reads in flight, the source of the default since; `.build.txt` says how) | `bb17ce77270ab35d6def4114f9b8e05b29788fa237053963b0a290abf64b390b` |
| Hardware handoff | `soc/overlay/llama_accel_v3_A16Q4.hwh` | `6826773f1e4801f9861f9c93405bcfb13dcdc02383af7b1c95e42946dce7b79b` |
| Kernel module, overlay | `soc/driver/soc_accel.ko`, `soc_accel.dtbo` | `483609d2…`, `19ffaa85…` |
| Model | accel-lm-5M QAT Q4_0, [Tractorman/accel-lm-5M-GGUF @ `38c65162`](https://huggingface.co/Tractorman/accel-lm-5M-GGUF/resolve/38c6516275b172e590e665e9f44d53620a8126e8/accel-lm-5M-QAT-Q4_0.gguf) (`soc/model/models.md`) | `9b2651c3749a68b75a7eaf576335e068fb9003cac18938fc4082fd55df870ee1` |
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
| Benchmark, MRD (`benchmark.py`) | **403 tok/s, score 100.0** (PR #111, the 8-read A16Q4 bitstream `e9299f5c`; three runs 405.3, 403.1, 400.0). The 2-read bitstream runs the engine at the same speed (853.0 against 851.7 us), and gave the same benchmark rate on tiny-lm-8M (283.0 / 289.3 / 288.5 tok/s at 2 / 4 / 8) |
| Graded run | not yet: the submission is staged |

## MRD compliance (#34)

| Metric | Target | A16Q4 | Measurement or estimate | Method | Margin |
| --- | --- | --- | --- | --- | --- |
| Decode speed | ≥ 0.5 tok/s | **403 tok/s** | measurement (board, MRD mode; not yet graded) | `benchmark.py` in MRD mode, PR #111's HAL | 800x |
| Accuracy | > 20.0 | **100.0** | measurement (board; not yet graded) | the course benchmark's score | +80 |
| Accelerator area | ≤ 0.5 mm² | **0.368 mm²** at 28 nm (0.943 mm² at 45 nm) | estimate | Genus on NanGate45 (FreePDK45), CACTI for the memories, 28 nm by ideal scaling (`soc/asic/`) | 26% under |
| Additional power | < 100 mW | **72.6 mW** at 45 nm (42.2 mW at 28 nm, scaled) | estimate | Genus with the switching activity of real tokens (SAIF, 99.99% of flip-flops) and clock gating; CACTI energies x access counts for the memories | 27% under at 45 nm |

Energy per token: 58.1 uJ at 45 nm, 33.8 uJ at 28 nm (scaled).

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
