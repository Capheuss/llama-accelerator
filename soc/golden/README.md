# GEMV golden model

Reference for every verification level of the Q8_0 GEMV accelerator. Spec: [INTERFACE.md](../docs/INTERFACE.md), sections 1, 3 and 8.
Checked against the Lab 2 part 3 scalar reference and against `ggml_vec_dot_q8_0_q8_0` on tensors dumped from the real
model. The HLS testbenches in `soc/hls/` and the HAL's software backend use it, so a change here affects both and needs
review. The register header `soc_accel_regs.h` (#9) lives here too and must match INTERFACE.md.

| File | What |
| --- | --- |
| `soc_accel_regs.h` | Register offsets and constants (shared with HLS and the HAL) |
| `gemv_q8_0.h/.c` | Golden model: hardware summation order, multi-vector jobs (`soc_gemv_hw_job`), ggml CPU orders, record pack/unpack, tolerance. Plain C, no ggml |
| `test_gemv_q8_0.c` | Host and AArch64 test with a pass/fail summary |
| `dump_vectors.py` | Writes test vectors from a GGUF model |
| `gemv_exact.h/.c` | **v3 (#104):** exact fixed-point golden model, Q8_0 x Q8_0 and Q4_0 x Q8_0 (`soc_gemv_row_exact`, `soc_gemv_exact_job`), the Q4_0 record (INTERFACE.md 11.3), the SOCGEMV2 vector format |
| `test_gemv_exact.c`, `check_exact.py`, `test_lab2_fixed.cpp` | Its test (float orders and ggml within tolerance, edge cases, job vs rows), the arbitrary-precision check of every case (Python fractions), and the bit-for-bit comparison with Lab 2 part 5's `quants_hls_fixed` in HLS C simulation |
| `capture_vectors.cpp`, `make_prompts.py`, `make_manifest.py` | #104's vectors and whole-model reference tensors from real llama.cpp runs; `vectors-manifest.json` lists them |
| `make_a16_vectors.c` | **#81:** A16-activation copies of #104's vectors, activations from its F32 reference tensors |
| `engine.h/.c`, `test_engine.c` | **#81 Part B:** the whole-model engine's golden model in fixed point (every stage and `soc_eng_forward`, one token through the whole model) and its tests against #104's reference tensors, stage by stage and the full forward pass against a double-precision pass (`make check-engine GOLDEN_OUT=<#104's vectors> MODEL_DIR=<gguf dir>`). Formats and results: [soc/hls/gemv_v3/engine/README.md](../hls/gemv_v3/engine/README.md) |
| `soc_accel_v3.h` | **#81:** v3 identity (`HW_VERSION` 2.0, design code in `HW_CAPS`), each design's records, job checks and size rule, the token job, model image and KV cache: the constants of INTERFACE.md section 11 |

## v3: exact fixed-point golden model (#104)

v3's cores (#81, option B) add every block term `dot_b x dw_b x da_b` exactly and round once to FP32, round to nearest
even. **The result is the correctly rounded exact dot product, independent of summation order**, so the cores must
match `soc_gemv_row_exact` bit for bit whatever their accumulator structure. Every finite FP16 is a multiple of 2^-24,
so each term is an integer multiple of 2^-48 below 2^99 in those units, and 160 blocks stay below 2^107: the model sums
in a 128-bit integer (Lab 2 part 5's `quants_hls_fixed` uses `ap_fixed<107,59>` for the same reason).

- **Q4_0:** value = nibble - 8; byte j of a block holds element j (low nibble) and element j + 16 (high nibble), as ggml.
- **Q4_0 weight record (INTERFACE.md 11.3):** the nb FP16 scales, zero-padded to 16 bytes
  (as the Q8_0 record), then each block's 16 bytes. `SOC_Q4_0_RECORD_BYTES(cols)`; changing it means changing
  `soc_q4_0_pack_row` and regenerating the vectors.
- **Inf/NaN scales** (FP16 exponent 31) are outside the domain (ggml never produces them); a row with one gives the
  quiet NaN `0x7fc00000`.
- Activations are always Q8_0 records, quantized with ggml's `quantize_row_q8_0_ref`.

```sh
make check-exact GGML_BUILD=<static ggml build> LAB2_PART5=<lab repo>/Lab2/part5
```

Results [M, x86 LRC host, GCC 8.5.0, ggml from this branch with `GGML_NATIVE=ON`]: 8,514 rows, 0 failed (7,840 also
against `ggml_vec_dot_q8_0_q8_0` and `ggml_vec_dot_q4_0_q8_0`); the arbitrary-precision check, 7,840 cases (3,920 per
format), 0 differ; Lab 2's `quants_hls_fixed`, 3,872 Q8_0 cases (those up to its 4,096 columns), 0 differ. Both checks
fail on a broken model whose ties round down instead of to even (31 and 5 cases differ). Not run: the AArch64 build against ggml's NEON
kernels on the board.

### A16 activations: the path without a quantizer (#81)

The Q4 design has no activation quantizer, and the Q8 design may skip one (#81). Their activations are
**A16 records (INTERFACE.md 11.3):** per 32-element block one int8 exponent
`e` (the nb exponents zero-padded to 16 bytes), then the `cols` int16 values; element = `v x 2^e`, with
`e` in -32 .. 8 (`SOC_A16_EXP_MIN`, `SOC_A16_EXP_MAX`). `SOC_A16_RECORD_BYTES(cols)`; 592 bytes at 288
columns. A core only shifts by the exponent, where Q8_0 needs a scale multiplier, and the engine may
write one exponent for every block.

- **Exact:** `soc_gemv_row_exact_a16` (`soc_gemv_exact_job_act` for jobs) sums in units of 2^-56 and
  rounds once to FP32, round to nearest even, like the Q8_0 path. One term is below 2^107 and 160 below
  2^115: a signed 116-bit accumulator for Q8_0 weights, 112 bits for Q4_0.
- **From F32:** `soc_a16_from_f32` is the reference conversion (the HAL for standalone GEMV jobs; the
  definition the engine's norm output matches): per block the smallest exponent at which every value
  rounds (nearest even) into +-32767; saturation only at exponent 8; an all-zero block gets -32; a block
  with a NaN or Inf gets exponent `0x7f`, which is out of range, so the row's result is NaN.
- **Domain:** an exponent outside -32 .. 8 gives the quiet NaN `0x7fc00000`, as an Inf or NaN scale does.
- **Vector files:** SOCGEMV2's former `reserved` field is `act_fmt` (0 Q8_0, 1 A16), so #104's files
  read unchanged.

`make check-exact` covers both weight formats against A16 (random rows over the exponent range and at
its ends, int16 limits including -32768, every weight-scale extreme at the accumulator bound,
cancellation, the domain, job vs rows) and checks `soc_a16_from_f32` against its definition from the
outside. Results [M, x86 LRC host, GCC 8.5.0, 2026-11-18]: 46,628 rows, 0 failed; the arbitrary-precision
check, 13,304 cases (2,732 Q8_0 x A16, 2,732 Q4_0 x A16, and the 3,920 each of before), 0 differ. Four
broken models fail: sign dropped (4,039 failures), exponent off by one (5,178), truncation instead of
rounding in the conversion (1), the conversion's rounding-overflow step removed (501). Logs:
`logs/golden-exact-*.log`.

#### A16 vectors (#81)

A copy of each of #104's 264 matrix files with the same weights and A16 activations, converted by
`soc_a16_from_f32` from the matrix's F32 input tensor in #104's reference tensors (q/k/v `attn_norm`, o
`kqv_out`, gate/up `ffn_norm`, down `ffn_swiglu`, output `result_norm`). Each file's tokens are the ones
its own Q8_0 activations dequantize to within half a step, which checks the mapping. The CPU reference
stored in these files is the row in double precision (no ggml kernel computes A16). They are what the
`A16Q8` and `A16Q4` cores are tested on (`accel_test --core A16Q4 --vectors <dir>`), and the HAL's tests can
use them the same way.

They live in `soc/golden/vectors-a16/<model>/<prompt>/{pp,dec0}/`, the same tree as #104's, and are not
committed (`*.bin` is git-ignored; 47 MB, mostly the same weights repeated per prompt and phase).
Regenerate them in about 10 s from #104's pinned download:

```sh
hf download Tractorman/accel-lm-5M-golden-vectors --repo-type dataset \
    --revision fda6a74d1fac1f7552b576cf28fbd3be292b9c4a --local-dir soc/golden/vectors   # #104's vectors, 90 MB
make -C soc/golden a16-vectors                                                         # writes soc/golden/vectors-a16/
```

`A16_OUT=<dir>` writes them elsewhere. The target builds `make_a16_vectors`, converts every `pp` and
`dec0` directory, then re-checks every file with `test_gemv_exact` (stored exact results bit for bit,
the double-precision order within tolerance). Each conversion prints the input tensor and tokens it
used; a file whose tokens cannot be matched fails. The output is deterministic: a change to
`soc_a16_from_f32` or to the A16 record means regenerating them.

[M, 2026-11-18, `logs/golden-a16-vectors-*.log`]: 264 files, all mapped, all bit exact.

### Golden vectors (#104)

The models are [Tractorman/accel-lm-5M-GGUF](https://huggingface.co/Tractorman/accel-lm-5M-GGUF) at
`38c6516275b172e590e665e9f44d53620a8126e8`: `accel-lm-5M-Q8_0.gguf` (all 23 matrices Q8_0, SHA-256 `dc51fc13…`) and
`accel-lm-5M-QAT-Q4_0.gguf` (all 23 Q4_0, quantization-aware trained, `9b2651c3…`). Llama, 3 layers, width 288, FFN 768,
6 heads of 48, context 512, vocabulary 4,096; matrices 288 x 288 (q, k, v, o), 768 x 288 (gate, up), 288 x 768 (down),
4,096 x 288 (output), all within today's limits.

`capture_vectors` runs a model in llama.cpp (CPU, one thread, no weight repacking, no flash attention) on a prompt, then
one greedy decode step, and writes:

- **`<model>/<prompt>/{pp,dec0}/<weight>.bin`:** one SOCGEMV2 file per matrix and phase: the whole matrix, the real
  activations (prompt processing: the first 8 tokens, one job; decode: 1 vector), the exact golden results, and ggml's
  CPU `vec_dot` on the same records. Every matrix of one token, both models: `accel_test --core <core> --vectors <dir>`
  reads the files whose formats are the core's (Q8_0 x Q8_0 for `v2`; the A16 cores use the A16 copies).
- **`<model>/<prompt>/{pp,dec0}/ref/<tensor>.f32`:** ggml's F32 whole-model reference tensors per layer (`attn_norm`;
  `Qcur`, `Kcur`: `#1` projection, `#2` per head, `#3` after RoPE; `Vcur`, `Vcur#2`; `kq_soft_max`, `kqv`, `kqv_out`,
  `attn_out`, `ffn_inp`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_swiglu`; `ffn_out` the down projection and `ffn_out#2`
  the residual; `l_out`), then `result_norm` and `result_output` (logits). Shapes in `ref/shapes.txt` and the manifest
  (ggml order, `ne0` fastest). In prompt processing the last layer's tensors after attention cover only the last token.
- `run.txt` per run: tokens, the generated token, and two checks: activation records that differ from the host CPU's
  own quantizer, and the model's own mul_mat outputs against the exact results (must be 0 beyond tolerance).

The prompts are the first public HellaSwag, ARC-Easy and IFEval item, rendered as the harness sends them through the
plain chat template (`make_prompts.py`).

```sh
make golden-vectors LLAMA_BUILD=<static build> GGML_BUILD=<same> HARNESS=<course harness> GOLDEN_OUT=<dir> \
     MODELS="<dir>/accel-lm-5M-Q8_0.gguf <dir>/accel-lm-5M-QAT-Q4_0.gguf" PYTHON=<python 3.8+>
```

It captures, re-checks every file with `test_gemv_exact` (stored exact results bit for bit, ggml within tolerance) and
rewrites `vectors-manifest.json` (every file with shape and SHA-256, the models' hashes, the prompts).

**Download** (90 MB, 1,032 files, public): the Hugging Face dataset
[Tractorman/accel-lm-5M-golden-vectors](https://huggingface.co/datasets/Tractorman/accel-lm-5M-golden-vectors) at
commit `fda6a74d1fac1f7552b576cf28fbd3be292b9c4a`. Every file matches `vectors-manifest.json` [M: fresh download, all
1,011 manifest hashes]:

```sh
hf download Tractorman/accel-lm-5M-golden-vectors --repo-type dataset \
    --revision fda6a74d1fac1f7552b576cf28fbd3be292b9c4a --local-dir soc/golden/vectors
```

They go in `soc/golden/vectors/`, git-ignored: the default `GOLDEN_OUT` of `make check-engine`, `a16-vectors` and
`golden-vectors`, and the default `ASIC_RUN` of `soc/asic/run_asic.sh`. `GOLDEN_OUT=<dir>` points anywhere else.

Build the golden model with `-ffp-contract=off`. The Makefile adds it after `CFLAGS`, so a `CFLAGS=` on the command line
cannot drop it. Changing `GGML_BUILD`, `LAB2_PART3`, `CFLAGS` or the compiler rebuilds everything (`bin/*/config.stamp`).

## Run

```sh
cd soc/golden
make check                                  # golden model only
make check LAB2_PART3=<lab repo>/Lab2/part3 GGML_BUILD=<ggml build dir> VECTORS=<vector dir>
make ARM=1 LAB2_PART3=... GGML_BUILD=<aarch64 ggml build dir>   # then run bin/arm/test_gemv_q8_0 on the board
```

`GGML_BUILD` is a CMake build of this repo with static `ggml-cpu` and `ggml-base`, for example:

```sh
cmake -S . -B <dir> -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release   # add -DCMAKE_TOOLCHAIN_FILE=ultra96_toolchain.cmake for AArch64
cmake --build <dir> --target ggml-cpu ggml-base
```

## Test vectors

```sh
make vectors MODEL=<model>.gguf VECTORS=<dir> PYTHON=<python with numpy and pyyaml>
```

One file per tensor: the first and last block's Q8_0 matrices and `output.weight`, 64 rows each (the first 16 and 48 random, seed 42). The activation follows the model's own path for one token. Output is deterministic; keep it outside the repository.

File layout (little-endian): `soc_gemv_vec_header` (88 bytes: magic `SOCGEMV1`, rows, cols, seed, reserved, name), then `rows` weight records, then one activation record, all in the record layout of INTERFACE.md section 3.1.

## Checks

| Check | Meaning |
| --- | --- |
| hw / cpu orders vs exact | Every order is within half the tolerance of the exact value |
| hw vs cpu-generic | Within `soc_gemv_close()` |
| multi-vector job vs single rows | `soc_gemv_hw_job` with 1, 2, 3 and `SOC_ACCEL_MAX_VECS` vectors gives the same bits as each row and vector alone, and leaves each result array's tail alone |
| row pieces vs whole job | A job over any split of the rows into two pieces gives the same bits as the whole job |
| cpu-generic unfused vs Lab 2 part 3 | Bit exact |
| cpu-generic vs ggml generic | Bit exact for one fused/unfused variant on every row |
| hw vs ggml native | Within tolerance. On x86, rows with an activation of -128 where the weight is negative are left out (ggml AVX2 overflows there, INTERFACE.md section 8) |
| neon emulation vs ggml native | Bit exact for one variant on every row (AArch64 only) |
