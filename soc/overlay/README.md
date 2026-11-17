# soc/overlay/

The committed hardware build that `submission.json` points at:

- `llama_accel.bit`: the bitstream
- `llama_accel.hwh`: its hardware handoff (same basename, required by the schema)

The register header is not here: it is `../golden/soc_accel_regs.h` (#9).

**Now committed:** `hls_macc.bit` and `hls_macc.hwh`, the course tutorial's MAC demo (#5, #6),
built by `../hls/hls_macc/run_hls.tcl` and the tutorial-specific `soc/vivado/hls_macc_bd.tcl` as of
commit `9cd447d4f` (WNS +6.256 ns; `.bit` sha256 `1d376cb9...2d19`). That script is retired: `../vivado/build.tcl`
builds the same design, minus the unused `M_AXI_HPM1_FPD` (#7). It is the bitstream for
the CPU-only submission; llama.cpp does not use it. `llama_accel.*` replaces it once our
accelerator has a bitstream (#17).

These are build outputs, committed because the grader needs them. Replace them only with the
output of `../vivado/build.tcl` from a committed source state, and commit its `<name>.build.txt`
with them: it records the commit, whether the tree was clean, the timing and both hashes. Quote it
in the PR. A `build.txt` saying the tree had uncommitted changes is not a committed source state.

## Updating submission.json

After every bitstream rebuild, from the repository root:

```sh
python3 scripts/make_submission.py      # rehash the .bit and .hwh named in submission.json
python3 scripts/check_submission.py     # schema rules, files present and tracked, hashes match
```

The first time, or to change the model, name everything explicitly:

```sh
python3 scripts/make_submission.py --bit soc/overlay/llama_accel.bit \
    --model-url <direct https URL ending in .gguf> [--model-sha256 <sha256>]
python3 scripts/check_submission.py --model   # also downloads the model and checks its hash
```

If the design needs a kernel module, commit the `.ko` and its device tree overlay `.dtbo` too, and
name both once (the grader `insmod`s the module, then applies the overlay):

```sh
python3 scripts/make_submission.py --ko <path>.ko --dtbo <path>.dtbo   # later reruns rehash them
python3 scripts/make_submission.py --no-kernel                         # drop the kernel block
```

Without `--model-sha256` the generator downloads the model to hash it. Pin Hugging Face URLs to
a commit (`/resolve/<commit>/`, not `/resolve/main/`) so a re-upload cannot change the file.

`gemv_v2.bit`, `.hwh` and `.build.txt` are GEMV v2 (#75, `soc/hls/gemv_v2/`): 250 MHz, its master
straight on HP1. `submission.json` does not point at them; the graded run uses v1 until v2 ships with
the cacheable result read-back (#77). They are named apart from v1 so the two never collide.
Rebuild with the command in `soc/hls/gemv_v2/README.md`.
