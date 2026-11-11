# GEMV golden model

Reference for every verification level of the Q8_0 GEMV accelerator. Spec: [INTERFACE.md](../docs/INTERFACE.md), sections 3 and 8.

| File | What |
| --- | --- |
| `soc_accel_regs.h` | Register offsets and constants (shared with HLS and the HAL) |
| `gemv_q8_0.h/.c` | Golden model: hardware summation order, ggml CPU orders, record pack/unpack, tolerance. Plain C, no ggml |
| `test_gemv_q8_0.c` | Host and AArch64 test with a pass/fail summary |
| `dump_vectors.py` | Writes test vectors from a GGUF model |

Build the golden model with `-ffp-contract=off`. The Makefile does this.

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
| cpu-generic unfused vs Lab 2 part 3 | Bit exact |
| cpu-generic vs ggml generic | Bit exact for one fused/unfused variant on every row |
| hw vs ggml native | Within tolerance. On x86, rows with -128 are left out (ggml AVX2 overflows on -128) |
| neon emulation vs ggml native | Bit exact for one variant on every row (AArch64 only) |
