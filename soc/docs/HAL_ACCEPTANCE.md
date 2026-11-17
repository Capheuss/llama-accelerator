# HAL and kernel driver integration acceptance

Refs [#15](https://github.com/Capheuss/llama-accelerator/issues/15) and [#19](https://github.com/Capheuss/llama-accelerator/issues/19).

The HAL now opens `/dev/soc_accel`, checks UAPI v2 and accelerator identity/capabilities, and maps registers and driver-allocated DMA memory. Constant Q8_0 weights are repacked once into a persistent arena, largest tensors first. Activations and results use a separate DMA buffer. Jobs pass physical addresses directly with XLATE disabled, then start and poll through MMIO with a bounded timeout; submission has no per-job ioctl or weight copy. The existing kernel module owns DMA allocations and register mappings. Its source and binaries are unchanged by this integration.

Partial offload leaves tensors that cannot fit on the CPU. Missing hardware selects CPU execution; a hardware error or timeout disables later submissions and recomputes the operation on the CPU. Strict mode aborts instead. Buffer writes/frees invalidate packed weights. The separate huge-page helper implements allocation-time CMA rejection (option 1): rejected pages remain held while replacements are allocated, then are released. Normal HAL allocation uses driver DMA buffers from CMA, so this exclusion applies to the contingency huge-page helper, not the driver's DMA arena.

## Provenance

Hardware acceptance used the implementation from the working tree based on `6ff29134c3ae6b781507e8ee0a26c2f4dc9d00c7`, before its PR commit existed. The PR carries that implementation onto current `dev`; a final PR commit was not rerun on the board. All 17 changed implementation/test files were compared byte for byte against that working tree during PR preparation; [source hashes](hal-acceptance/implementation-sha256.txt) identify them. Binary hashes below identify the artifacts actually tested. The board was Ultra96, kernel `5.15.19-xilinx-v2022.1`.

The accelerator was **our 150 MHz GEMV design**, from [PR #73](https://github.com/Capheuss/llama-accelerator/pull/73), commit `876b85eac3eccd05b420a9bbc4da8c29974fb7c1`. The tutorial MAC design was only restored as the idle design after testing.

| Tested artifact | SHA-256 |
| --- | --- |
| `llama_accel.bit` | `461de0fd7ce3ad4538732245f439550a03db84d9fa843175941f207a9fce3a48` |
| `llama_accel.hwh` | `f7a55c34904bdfc9cde15b1d21f55023146babc900f00ff10312f55cac5d57bf` |
| `soc_accel.ko` | `98017577ce79fc877e6c4b8d4f82d55b5689b27338698433a7a4fbe3f5d84a48` |
| `soc_accel.dtbo` | `19ffaa85e008f3196c4ae4430ea0b952a4fb5962002c94643ab091471bd85509` |
| `libggml-cpu.so.0` | `31c7aa839680595f638097279225d2ebad774d15d85510b2a2b62a1fecb9c2d2` |
| `llama-cli` | `4637bbf819d374c21e9efe92823e9abdf284123208f3991e43cf581856fc0e2b` |
| `llama-server` | `80affc21edd5f38578d3f114202326fe9c06aac33aa49ead532de1dd8f3460d3` |

Raw selected stdout/stderr and HTTP responses are preserved in [hal-acceptance/](hal-acceptance/). Files ending `.log.txt` or `.err.txt` are copies of the original logs, including failures, rather than reconstructed output. The complete local archive remains in ignored `logs/hal-integration/hardware-acceptance/acceptance-evidence.tar.gz`.

## Hardware results

All numbers in this section are measured from the saved evidence. CLI validation used `SOC_ACCEL_BACKEND=device SOC_ACCEL=validate GGML_CPU_TILED_MM=0`, greedy sampling, seed 1, one thread, and `--no-warmup`. Qwen used `-t 1 -tb 1 -st`, prompt `Explain why the sky is blue.`, and `-n 64`; partial offload used `SOC_ACCEL_ARENA_MB=64` and `-n 8`. TinyStories used `Once upon a time` and 64 tokens.

| Check | Observed result | Evidence |
| --- | --- | --- |
| TinyStories validation | 2,235 device jobs; 3,699,153 validated rows; 0 bad rows, hardware errors or timeouts | [validation stderr](hal-acceptance/tiny-hal-transcript-validate.err.txt) |
| Qwen full arena | 11,852 device jobs; 40,503,808 validated rows; 0 bad rows, hardware errors or timeouts; 169 tensors packed, 0 skipped | [Qwen stderr](hal-acceptance/qwen.err.txt) |
| Qwen memory/repack | 512 MiB arena; 2.189583370 s repack; peak RSS 992,828 KiB | [Qwen stderr](hal-acceptance/qwen.err.txt) |
| Qwen partial arena | 64 MiB; 16 tensors packed, 153 skipped; 208 device jobs; 3,214,848 validated rows; 0 bad rows, hardware errors or timeouts | [partial stderr](hal-acceptance/partial.err.txt) |
| Missing driver | Off/on/validate short CLI transcripts match; device unavailable logged and 0 accelerated jobs | [fallback output](hal-acceptance/fallback.log.txt) |

The partial-run `fallback backend_error: 6890` counter includes expected arena misses. It does **not** mean 6,890 hardware failures: separate `errors=0` and `timeouts=0` counters establish that distinction. HAL `jobs` counts successful output vectors, while `device_jobs` counts actual hardware submissions including batching and splits.

For HTTP checks, `SOC_ACCEL=on` launched `llama-server -m <qwen-q8.gguf> -t 1 -tb 1 --host 127.0.0.1 --port 18097 --no-warmup`. A standard-library Python wrapper polled `/health`, then POSTed `/completion` with `{"prompt":"Explain why the sky is blue.","n_predict":8,"temperature":0,"seed":1}`. Times below start at process launch, except decode rate, which comes directly from the response's `timings.predicted_per_second`.

| Mode | Ready | First completed response | Decode rate | Evidence |
| --- | --- | --- | --- | --- |
| Full: CPUs 0-3 online, CPU0 1,199,999 kHz | 9.264476 s | 11.558237 s | 3.783178 tokens/s | [HTTP response](hal-acceptance/server-result.json), [server log](hal-acceptance/server.log.txt) |
| MRD: CPU0 only, 299,999 kHz | 30.136415 s | 32.973759 s | 3.240378 tokens/s | [mode](hal-acceptance/mode-mrd.log.txt), [HTTP response](hal-acceptance/mrd-server-result.json), [server log](hal-acceptance/mrd-server.log.txt) |

Both server runs packed 169 tensors into 512 MiB and recorded 1,548 device jobs with zero hardware errors/timeouts. Peak RSS was 992,044 KiB (full) and 992,048 KiB (MRD). Repack took 1.788381528 s and 5.517870523 s respectively. These short eight-token HTTP samples demonstrate actual model execution through the HAL and driver, and startup within 300 s. They are not sustained throughput results, a paired CPU speedup measurement, the full accuracy suite, or an autograder score. Validation-mode CLI timings include CPU reference computation and must not be presented as normal decode throughput. Process RSS and DMA arena capacity are separate quantities, not total physical board memory usage.

## Errors encountered and remaining limits

- The initial CPU-versus-FPGA 64-token TinyStories transcript comparison **failed**. FPGA `on` and `validate` text matched each other and the software golden hardware-arithmetic transcript exactly, with zero out-of-bound rows. Accumulation-order precision differences can change greedy token choices. This is numerical validation success, not a bit-exact CPU transcript pass or proof of task accuracy. [Original failure output](hal-acceptance/acceptance.log.txt) and [golden validation](hal-acceptance/tiny-golden.err.txt) are preserved.
- An SSH terminal caused initial CLI output to bypass redirected stdout. Running the harness detached with `setsid -w` corrected capture. The board lacked `/usr/bin/time`; Python monotonic timing and `resource.getrusage` supplied timing/RSS without installing packages.
- The MRD cleanup used relative paths after entering its result directory, so two restoration commands failed. Module/overlay removal succeeded; CPU mode and idle bitstream were then restored explicitly and verified. [Final board state](hal-acceptance/final-state.log.txt) records four online cores at the original 1,199,999 kHz, no accelerator device/module/overlay, and successful idle-overlay PS checks. No inference process was left running.
- Missing-driver CPU fallback was exercised with the CLI. A separate missing/wrong-bitstream **server** acceptance run is not established by these logs, so that issue criterion remains open. Startup ABI/identity/error paths are covered by host mocks. Strict-mode and hardware error injection were host tests, not faults deliberately triggered on the board.
- The CMA exclusion regression is a host test with mocked pages. Driver-backed hardware inference does not itself exercise the contingency huge-page path.

## Host and build verification

The implementation was built for x86 with acceleration ON and OFF, and cross-built for AArch64, including CLI/server. With `GGML_NATIVE=OFF GGML_LLAMAFILE=OFF`, the three HAL CTests passed (graph tests set `SOC_ACCEL_BACKEND=model GGML_CPU_TILED_MM=0`). Driver initialization/submission tests use mocked system calls/registers and golden arithmetic; they cover errors, timeout, permanent disable, resource cleanup, batching, row splits, invalidation and partial offload. Sanitizer runs (address, undefined behavior and leak) passed. `make -C soc/sw check BIN=<scratch>/pinned-tests` passed the pinned-memory/CMA regression. Optional GGUF round trips covered all 34 TinyStories Q8_0 tensors (105,122 rows) and all 170 Qwen Q8_0 tensors (608,000 rows).

PR preparation on base `01bb4f7bbe676c751088e08ce7ae59f9e8635e31` rebuilt CLI/server and all three HAL tests using GCC 14. The focused CTests passed 3/3 in 46.67 s: [output](hal-acceptance/pr-ctest.txt). Both model round trips passed again: [output](hal-acceptance/pr-roundtrip.txt). The pinned-memory check passed using ordinary-memory fallback on the host, and its mocked CMA exclusion test passed: [output](hal-acceptance/pr-pinned.txt). This does not establish privileged host huge-page allocation. The full `scripts/lint.sh` passed using its pinned tools under Python 3.11.

Reproduce the host checks using [HAL README](../../ggml/src/ggml-cpu/soc-accel/README.md); historical outputs are included in [hal-acceptance/](hal-acceptance/). No issue acceptance boxes are changed by this report.
