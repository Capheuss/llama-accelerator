# llama-bench output for MNN-Pocket-0.3B-Instruct-Q8_0.gguf

File SHA-256 `31eb5db92b2e02a80e9e3a9316aa83120cbee98e4f4a22ca19015ba601dbd690` (the MNN-Pocket-0.3B model, not Qwen).
Command: `llama-bench -m MNN-Pocket-0.3B-Instruct-Q8_0.gguf -t <4 or 1> -p 64 -n 0|-p 0 -n 32 -r 1 --no-warmup`
(with `GGML_OP_TIMERS=1` for the timer runs; the `tiled-*` sections set `GGML_CPU_TILED_MM` as named).

About the "qwen3 1.7B" label in the first column: `llama-bench` builds it from the GGUF metadata, not from the file name.
"qwen3" is the architecture of this model. "1.7B" is only a size class: `src/models/qwen3.cpp:7` gives every 28-layer qwen3
model whose hidden size is not 1024 the label 1.7B, and this model has hidden size 896. The parameters (361.55 M) and size
(366.51 MiB) in the same rows are those of the MNN file; the Qwen2.5-0.5B file reads 630.17 M and 638.74 MiB.

## full-pp
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            pp64 |         13.95 ± 0.00 |

## full-tg
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            tg32 |          9.13 ± 0.00 |

## mrd-pp
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       1 |            pp64 |          0.82 ± 0.00 |

## mrd-tg
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       1 |            tg32 |          0.64 ± 0.00 |

## tiled-default
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            pp64 |         13.98 ± 0.00 |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            tg16 |          6.89 ± 0.00 |

## tiled-off
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            pp64 |         13.95 ± 0.00 |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            tg16 |          9.17 ± 0.00 |

## tiled-force
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            pp64 |         13.98 ± 0.00 |
| qwen3 1.7B Q8_0                | 366.51 MiB |   361.55 M | CPU        |       4 |            tg16 |          9.16 ± 0.00 |

