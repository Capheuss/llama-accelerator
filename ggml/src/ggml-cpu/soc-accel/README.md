# SoC accelerator HAL

`GGML_SOC_ACCEL` defaults to ON. At CPU initialization the HAL opens `/dev/soc_accel`, checks driver UAPI version 2, maps the register window, waits at most two seconds for idle, and runs the zero-row probe. The grader must load a bitstream containing the accelerator before exposing this device: a read of an unconfigured PL address can stall the AXI bus.

`SOC_ACCEL=off|on|validate` selects CPU execution, acceleration, or acceleration with CPU comparison. `SOC_ACCEL_BACKEND=device|model` defaults to `device`; `model` packs accelerator records and runs the golden hardware arithmetic in software. Golden arithmetic is compiled with FP contraction disabled. Validation uses the element-magnitude error bound in INTERFACE.md section 8, including cancellation-heavy outputs, rather than a fixed relative tolerance. `SOC_ACCEL_STRICT=1` aborts on unavailable hardware or failed operations. Without strict mode, a missing device logs once and uses the CPU. A hardware error or timeout disables subsequent submissions; the HAL recomputes the affected output on the CPU. `SOC_ACCEL_TIMERS=1` (device backend) times each phase of a device call (NaN scan, weight lookup, activation pack and copy, register writes, polling, result `DC CIVAC`, result copy) with the A53 counter and prints the totals and the mean per device job at exit; it is off by default.

Before graph execution, the HAL gathers constant two-dimensional Q8_0 matmul weights, deduplicates data pointers, and sorts by accelerator record size, largest first. It packs scales, zero padding, and values once into driver DMA buffers. Allocations start at 128 MiB (256 MiB for large matrices), halve on failure down to 4 MiB, and split matrices at whole rows. The 2 MiB I/O allocation precedes weight allocations. `SOC_ACCEL_ARENA_MB` limits weight capacity for partial-offload tests; tensors that cannot fit use the CPU.

The matmul hook runs after ggml's activation-quantization barrier. Each job batches up to the probed vector limit, lowers vector count before splitting rows, and obeys `soc_accel_job_fits`. Activations use the uncached I/O buffer. Result arrays use a separate result buffer mapped cacheable (#77): after each job finishes, the HAL runs `DC CIVAC` over the result area, then copies results at cached speed (INTERFACE.md 6.2, 6.3). It never writes the result buffer, so no clean is needed before `AP_START`. Weight buffers stay uncached. The HAL requires driver uapi version 3. Jobs use physical DMA addresses with XLATE disabled, so no chunk table is required. Submission and polling use mapped registers; no ioctl is issued per job. DMA buffers remain mapped after a timeout and are released at process exit, when the driver handles any still-busy IP.

Host buffer writes and frees invalidate cached source weights. Invalidated arena space is reused on subsequent graphs; driver buffers remain owned for the process lifetime. Source weights must remain immutable between graph preparation and execution. Direct writes through a raw tensor pointer require the caller to invalidate or rebuild the backend; backend tensor-set and buffer-free APIs handle invalidation automatically. As with the existing HAL, graph execution is serialized within a process.

Exit diagnostics report successful output vectors/rows, CPU fallback counts, device job count, allocated weight bytes, skipped tensors, repack time, hardware errors, timeouts, and process peak RSS. Device job counts include buffer pieces and row splits; the HAL's `jobs` counter counts successful output vectors.

The separate `soc/sw/pinned_mem` huge-page helper always excludes CMA. It discovers the single CMA range from debugfs or the kernel log, or accepts `SOC_PM_CMA=BASE:MB`. Unknown or ambiguous ranges refuse physical huge-page allocation. Refused pages stay mapped until replacement allocation ends, then are released. This helper is a contingency tool; the normal HAL uses driver buffers, and absence of the driver selects CPU execution.

## Host verification

Build `test-soc-accel`, `test-soc-driver`, `test-soc-driver-init`, `llama-cli` and `llama-server` with `GGML_SOC_ACCEL=ON`. Set `GGML_LLAMAFILE=OFF` and `GGML_CPU_TILED_MM=0` when testing the HAL on x86, so optimized host kernels do not bypass it.

```sh
SOC_ACCEL_BACKEND=model GGML_CPU_TILED_MM=0 <build>/bin/test-soc-accel
<build>/bin/test-soc-driver <tinystories-q8.gguf> <qwen-q8.gguf>
<build>/bin/test-soc-driver-init
make -C soc/sw check BIN=<scratch>/pinned-tests
EXPECT_ACCEL=0 SOC_ACCEL_BACKEND=device soc/tests/hal_transcript_test.sh <build>/bin/llama-cli <tinystories-q8.gguf> 8
```

The driver test uses memory-backed registers and the golden model for DMA emulation. It covers all return codes, timeout, permanent disable, multi-vector jobs, split DMA buffers, exact repack/unpack, partial offload, result padding, tensor views and buffer lifetime invalidation. Optional GGUF arguments stream and round-trip every Q8_0 tensor. The initialization test replaces OS operations to exercise ABI, mapping, identity, capability, allocation, address-range and timeout failures, including resource cleanup. The graph test requires bit-exact golden-model output and verifies the interface tolerance can reject an error the old relative bound accepted. The CMA helper regression proves that a rejected page remains held while two non-CMA replacements are allocated.

Recorded TinyStories and Qwen hardware results, artifact hashes, errors, and verification limits are in [HAL_ACCEPTANCE.md](../../../../soc/docs/HAL_ACCEPTANCE.md). Future board verification requires a matching accelerator bitstream and team coordination before loading the driver/overlay. Record board mode, bitstream hash, repack time, peak RSS, server startup time, and validation counters. Host emulation and cross-compilation do not establish board correctness or performance.
