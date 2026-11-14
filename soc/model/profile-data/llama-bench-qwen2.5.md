# llama-bench output for qwen2.5-0.5b-instruct-q8_0.gguf

File SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` (the baseline model). Same commands as
`llama-bench-mnn-pocket-0.3b.md`. The "qwen2 1B" label is `llama-bench`'s architecture and size class.

## qwen2.5-0.5b full-pp
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1B Q8_0                  | 638.74 MiB |   630.17 M | CPU        |       4 |            pp64 |          9.84 ± 0.00 |

## qwen2.5-0.5b full-tg
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1B Q8_0                  | 638.74 MiB |   630.17 M | CPU        |       4 |            tg32 |          5.62 ± 0.00 |

## qwen2.5-0.5b mrd-pp
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1B Q8_0                  | 638.74 MiB |   630.17 M | CPU        |       1 |            pp64 |          0.58 ± 0.00 |

## qwen2.5-0.5b mrd-tg
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1B Q8_0                  | 638.74 MiB |   630.17 M | CPU        |       1 |            tg32 |          0.40 ± 0.00 |

