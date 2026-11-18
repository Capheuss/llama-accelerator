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
| 2 (#85, #90) | 2026-11-17 | `fb7ded0c` | Same as iteration 1 (v1, #19's HAL) | LFM2.5-350M Q8_0 (#85 linked `/resolve/main/`; #88 pinned it to `657e078c` before the release) | **51.1, 4.59 tok/s**, all 50 items in 7.6 min, server ready in 34.7 s ([`results/group-2/fb7ded0c1335.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/fb7ded0c1335.json)) |
| 3 (#94, #96, #97) | 2026-11-18 | `7e073770` | **v2** at 250 MHz on HP1 (`llama_accel_v2.bit` `4c44d31e…`), #77's cacheable result read-back (#93's HAL, `soc_accel.ko` `483609d2…`), #94's poll fix | tiny-lm-8M Q8_0 (ours) | **26.2, 40.08 tok/s**, all 50 items in 118 s, server ready in 1.7 s, fclk0 250 MHz, clean unload; on the Pareto front until iteration 5 ([`results/group-2/7e0737703e42.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/7e0737703e42.json)). Board, MRD, beforehand: 26.2 at 41.25 (#94) and 41.1 tok/s (#96, twice) [M]. Its score is chance-level (it answers "A" to every HellaSwag and ARC item); over five public item samples on LRC it averages 21.2, 2 of 5 below 20 [M] |
| 4 (#98, #100) | 2026-11-18 | `8e0e2115` | Same as iteration 3 (v2, #93's HAL and module, #94's poll fix) | LFM2.5-350M Q8_0 (pinned `657e078c`) | **51.1, 6.89 tok/s**, all 50 items in 328 s, server ready in 37.4 s, fclk0 250 MHz, clean unload ([`results/group-2/8e0e21151713.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/8e0e21151713.json)). Same model as iteration 2, so the hardware's effect alone: **1.50x** (6.89 against 4.59 tok/s), identical score and section scores |
| 5 (#102) | 2026-11-18 | `5fc07754` | Same as iteration 3 | tiny-lm-8M **fine-tuned** Q8_0 (ours) | **Graded: 32.4, 61.36 tok/s**, all 50 items in 73 s, server ready in 1.7 s, fclk0 250 MHz, clean unload; **on the Pareto front**, replacing iteration 3 ([`results/group-2/5fc07754adfd.json`](https://github.com/ECE382M-20/results/blob/main/results/group-2/5fc07754adfd.json)). Board, MRD, v2, #94 beforehand (`tinylm_board_run-20261117-210826.log`): **32.4, 59.09 tok/s** decode, 201.7 prefill, all 50 items in 47 s, 43 of 43 tensors on the accelerator, 0 timeouts, peak RSS 65.3 MB [M]. Faster than iteration 3's model because its IFEval answers are short and stop. LRC CPU, five public item samples: **mean 30.6** (25.2 to 34.3), none below 20; IFEval 70 against 25 for the original [M] |

Iteration 2 changes only the model, so its difference from iteration 1 is the model's alone: 1.69x the speed (4.59 against 2.71 tok/s) for 1.3 points of score (51.1 against 52.4) [M]. Iteration 3 changes the hardware
(v2), the result read-back (#77) and the model (tiny-lm-8M) together, so its result can't be split between them; the
board runs above are the per-change reference.

## Model files

| Model | Quant | Used for | Pinned link | SHA-256 | Size (bytes) |
| --- | --- | --- | --- | --- | ---: |
| Qwen2.5-0.5B-Instruct | Q8_0 | Iterations 0 and 1; HAL board validation (#80); Lab 1 reference | [Qwen/Qwen2.5-0.5B-Instruct-GGUF @ `9217f5db`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf) | `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` | 675,710,816 |
| LFM2.5-350M | Q8_0 | Iteration 2 (#85); CPU-only sweep row J in [baseline.md](baseline.md) | [LiquidAI/LFM2.5-350M-GGUF @ `657e078c`](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/657e078c94084481950a2d555a941481f715536b/LFM2.5-350M-Q8_0.gguf) | `be036a757295e550098b85e13f6af2735d0fa73b41e1156a40c7d8e8e32a5766` | 379,217,632 |
| MNN-Pocket-0.3B-Instruct | Q8_0 | Model M: profiling (#3), #18's board test case list, #75's job timings | [taobao-mnn/MNN-Pocket-0.3B-GGUF @ `791b7e92`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-GGUF/resolve/791b7e92fa790a5ca5bbd7604feb1ce1d2429d14/MNN-Pocket-0.3B-Instruct-Q8_0.gguf) | `31eb5db92b2e02a80e9e3a9316aa83120cbee98e4f4a22ca19015ba601dbd690` | 386,751,520 |
| tiny-lm-8M | Q8_0 | Candidate (#94); converted by us from [sixf0ur/tiny-lm-8M @ `e9b3815b`](https://huggingface.co/sixf0ur/tiny-lm-8M/tree/e9b3815b72efdc9e97c17e292121b641e200d58c) (CC BY 4.0) | [Tractorman/tiny-lm-8M-Q8_0-GGUF @ `1a3c8a86`](https://huggingface.co/Tractorman/tiny-lm-8M-Q8_0-GGUF/resolve/1a3c8a8615b2a7e0f8ae1deecf61ca33464b137a/tiny-lm-8M-Q8_0.gguf) | `d2227b07595c0129be6066c0f6c6b552357d5c2a80c308ee8d2eb4af4a4b8733` | 8,960,448 |
| tiny-lm-8M fine-tuned | Q8_0 | Iteration 5; full fine-tune of tiny-lm-8M on 33,000 generated instruction-following examples (formatting rules, answers from [sixf0ur/nano_wiki](https://huggingface.co/datasets/sixf0ur/nano_wiki), CC BY 4.0) and nano_wiki text; 512-token context, plain chat template | [Tractorman/tiny-lm-8M-Q8_0-GGUF @ `39e86503`](https://huggingface.co/Tractorman/tiny-lm-8M-Q8_0-GGUF/resolve/39e865036e9c46f4fd427db69d32d87e21e321e8/tiny-lm-8M-ft-Q8_0.gguf) | `ac0e48a60ae9bf4a8a9f27333d140a37612411be5e0293b334e175353c38c470` | 8,960,128 |
| TinyStories-gpt-0.1-3M | Q8_0 | HAL smoke and transcript tests (#13, #80) | [afrideva/Tinystories-gpt-0.1-3m-GGUF @ `3cad9ac6`](https://huggingface.co/afrideva/Tinystories-gpt-0.1-3m-GGUF/resolve/3cad9ac61b9fa06f2647b6b77d38640bfa1766aa/tinystories-gpt-0.1-3m.Q8_0.gguf) | `146003d05fdde06675dc2ee6102c067c356a12de7402b85f10f10bdbb2c6d353` | 9,576,704 |

Hashes and sizes were read from the Hugging Face API at each pinned commit (2026-11-17), and match `submission.json` and
[baseline.md](baseline.md) where those record them.
