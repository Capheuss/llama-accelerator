# soc/model/

The performance, power and area model in Python (#22, PLAN.md section 9), and the
measurements that calibrate it as CSV (including `iterations.csv`, #2). Mark every number as
measured or estimated, and give the source of each measurement.

This Python is type-checked by `scripts/lint.sh`.

## iterations.csv

One row per pass through the design loop (PLAN.md section 10.1). Add a row with the same columns:

- `iteration`: pass number from PLAN.md (0 is the CPU-only baseline), `date`: YYYY-MM-DD.
- `commit`, `model_file`, `model_sha256`: what was built and measured. Leave the accelerator
  columns (`accel_params`, `lut`, `ff`, `dsp`, `bram`, `wns_ns`) empty for CPU-only rows.
- `pred_*` columns are the model's prediction made **before** the run. `full_tok_s`, `mrd_tok_s`, `score`
  and `peak_rss_mb` are measured: copy them from the `runs.csv` row that `soc/tests/run_bench.sh`
  wrote, and put that run's JSON path in `run_json`. Never fill a measured column with an estimate.
- Use one line per row and no commas inside a cell (put prose in `notes`).

Measure with `soc/tests/board_mode.sh full|mrd` then `soc/tests/run_bench.sh full|mrd <model>`;
`soc/tests/decode_test.sh full|mrd <model>` gives the deterministic decode check. Per-op timers: set
`GGML_OP_TIMERS=1` when running `llama-cli` or `llama-server` and read the `OPTIMER` lines on stderr. They are
printed when the process exits normally or is stopped with SIGTERM or SIGINT, not after SIGKILL. Under
`run_bench.sh` pass `--verbose`, or the harness deletes the server log that holds them.

The grader runs `llama-server -t 1 -tb 1` on one core at 300 MHz, so only an MRD-mode run (`nproc` 1) is
comparable to a graded number. A full-mode run is for the iteration loop only.
