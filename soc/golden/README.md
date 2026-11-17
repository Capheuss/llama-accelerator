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
