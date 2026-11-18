# Models per iteration

Every model we have submitted or tested on the accelerated path, with the exact file: a Hugging Face link pinned to a
repository commit, and the file's SHA-256. The SHA-256 is the Hugging Face LFS object id: the value
`submission.json`'s `model.sha256` must hold, which `scripts/check_submission.py --model` checks.

Add a row to the first table for every submission, and to the second for every new model file, in the same PR that
changes `submission.json`. Pin URLs as `/resolve/<commit>/`, never `/resolve/main/`, so a re-upload cannot change the
file (FINAL_PROJECT_CONTEXT.md). The CPU-only sweeps of other models and quantizations are in [baseline.md](baseline.md).

## Graded submissions

| Iteration | Date | Master commit | Design | Model | Result |
| --- | --- | --- | --- | --- | --- |
| 0, CPU-only (#5) | 2026-11-12 | `334bc973f` | CPU only (`hls_macc.bit` tutorial design loaded) | Qwen2.5-0.5B-Instruct Q8_0 | Timed out at the 1-hour limit after 22 of 50 items; no score published |
| 1, G1 (#21, #28) | 2026-11-17 | `5fedcf69` | GEMV v1 at 150 MHz on HP0 (`llama_accel.bit` `461de0fd…`), #19's HAL, `soc_accel.ko` `98017577…` | Qwen2.5-0.5B-Instruct Q8_0 | **52.4, 2.71 tok/s**, all 50 items in 13.1 min ([`results/group-2/5fedcf6998a7.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/5fedcf6998a7.json)) |
| 2 (#85, #90) | 2026-11-17 | `fb7ded0c` | Same as iteration 1 (v1, #19's HAL) | LFM2.5-350M Q8_0 (URL in `submission.json` was `/resolve/main/`; the file is the one pinned below) | **51.1, 4.59 tok/s**, all 50 items in 7.6 min, server ready in 34.7 s ([`results/group-2/fb7ded0c1335.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/fb7ded0c1335.json)) |

Iteration 2 changes only the model, so its difference from iteration 1 is the model's alone: 1.69x the speed (4.59 against 2.71 tok/s) for 1.3 points of score (51.1 against 52.4) [M]. v2 (#78) and the
cacheable read-back (#77) follow in a later iteration on a fixed model.

## Model files

| Model | Quant | Used for | Pinned link | SHA-256 | Size (bytes) |
| --- | --- | --- | --- | --- | ---: |
| Qwen2.5-0.5B-Instruct | Q8_0 | Iterations 0 and 1; HAL board validation (#80); Lab 1 reference | [Qwen/Qwen2.5-0.5B-Instruct-GGUF @ `9217f5db`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf) | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` | 675,710,816 |
| LFM2.5-350M | Q8_0 | Iteration 2 (#85); CPU-only sweep row J in [baseline.md](baseline.md) | [LiquidAI/LFM2.5-350M-GGUF @ `657e078c`](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/657e078c94084481950a2d555a941481f715536b/LFM2.5-350M-Q8_0.gguf) | `be036a757295e550098b85e13f6af2735d0fa73b41e1156a40c7d8e8e32a5766` | 379,217,632 |
| MNN-Pocket-0.3B-Instruct | Q8_0 | Model M: profiling (#3), #18's board test case list, #75's job timings | [taobao-mnn/MNN-Pocket-0.3B-GGUF @ `791b7e92`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-GGUF/resolve/791b7e92fa790a5ca5bbd7604feb1ce1d2429d14/MNN-Pocket-0.3B-Instruct-Q8_0.gguf) | `31eb5db92b2e02a80e9e3a9316aa83120cbee98e4f4a22ca19015ba601dbd690` | 386,751,520 |
| TinyStories-gpt-0.1-3M | Q8_0 | HAL smoke and transcript tests (#13, #80) | [afrideva/Tinystories-gpt-0.1-3m-GGUF @ `3cad9ac6`](https://huggingface.co/afrideva/Tinystories-gpt-0.1-3m-GGUF/resolve/3cad9ac61b9fa06f2647b6b77d38640bfa1766aa/tinystories-gpt-0.1-3m.Q8_0.gguf) | `146003d05fdde06675dc2ee6102c067c356a12de7402b85f10f10bdbb2c6d353` | 9,576,704 |

Hashes and sizes were read from the Hugging Face API at each pinned commit (2026-11-17), and match `submission.json` and
[baseline.md](baseline.md) where those record them.
