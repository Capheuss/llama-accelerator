#!/bin/sh
# Run benchmark.py once and log the conditions it ran under (#2).
#   run_bench.sh full|mrd <model.gguf> [extra benchmark.py args]
# Refuses to run unless the board is already in the requested mode (set it with board_mode.sh),
# and fails if the mode changed during the run. Writes $OUT_DIR/<stamp>-<mode>-<model>.json (the
# benchmark report plus a "conditions" block) and appends one row to $OUT_DIR/runs.csv.
# Environment: BENCH_DIR (llama-bench checkout), SERVER (llama-server binary), OUT_DIR (logs),
# THREADS (default nproc), BITSTREAM (file to hash, optional), PL_CLK_MHZ (recorded as given),
# COMMIT (default: taken from the server's --version).
# Op timers: set GGML_OP_TIMERS=1 and pass --verbose. Without --verbose benchmark.py deletes the server's
# log after a successful run, and the OPTIMER lines (written to the server's stderr) go with it.
# Comparability: the grader runs llama-server with -t 1 -tb 1 on one core at 300 MHz, so only a run in
# mrd mode (nproc 1) is comparable to a graded number. A full-mode run is for the iteration loop only.
set -eu

[ $# -ge 2 ] || { echo "usage: $0 full|mrd <model.gguf> [benchmark.py args]" >&2; exit 2; }
MODE=$1; MODEL=$2; shift 2
case "$MODE" in full|mrd) ;; *) echo "mode must be full or mrd" >&2; exit 2 ;; esac

HERE=$(cd "$(dirname "$0")" && pwd)
BENCH_DIR=${BENCH_DIR:-$HOME/llama-bench}
SERVER=${SERVER:-$HOME/llama-bin/llama-server}
OUT_DIR=${OUT_DIR:-logs}
THREADS=${THREADS:-$(nproc)}
mkdir -p "$OUT_DIR"

now_mode() { "$HERE/board_mode.sh" show | sed -n 's/^mode: //p'; }
[ "$(now_mode)" = "$MODE" ] || { echo "run_bench: board is in '$(now_mode)' mode, not $MODE. Run: sudo $HERE/board_mode.sh $MODE" >&2; exit 1; }

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=$OUT_DIR/$STAMP-$MODE-$(basename "$MODEL" .gguf).json
BUILD=$("$SERVER" --version 2>&1 | head -2 | tr '\n' ' ')
COMMIT=${COMMIT:-$(echo "$BUILD" | sed -n 's/.*commit \([0-9a-f]\{7,\}\).*/\1/p')}
MODEL_SHA=$(sha256sum < "$MODEL" | cut -d' ' -f1)
BIT_SHA=none; [ -z "${BITSTREAM:-}" ] || BIT_SHA=$(sha256sum < "$BITSTREAM" | cut -d' ' -f1)

START=$(date +%s)
python3 "$BENCH_DIR/benchmark.py" --llama-server "$SERVER" --model "$MODEL" --threads "$THREADS" \
    --report --out "$OUT" "$@"
WALL=$(( $(date +%s) - START ))
[ "$(now_mode)" = "$MODE" ] || { echo "run_bench: board mode changed during the run, discard $OUT" >&2; exit 3; }

# Values go in through the environment and the heredoc is quoted, so a quote or backslash in a
# filename or in the --version text cannot change the Python.
MODE=$MODE COMMIT=$COMMIT BUILD=$BUILD MODEL_NAME=$(basename "$MODEL") MODEL_SHA=$MODEL_SHA BIT_SHA=$BIT_SHA \
PL_CLK_MHZ=${PL_CLK_MHZ:-n/a} THREADS=$THREADS NPROC=$(nproc) WALL=$WALL STAMP=$STAMP \
CUR_KHZ=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) \
python3 - "$OUT" "$OUT_DIR/runs.csv" <<'EOF'
import csv, json, os, sys
out, csv_path = sys.argv[1:]
e = os.environ
r = json.load(open(out))
c = dict(mode=e["MODE"], commit=e["COMMIT"], build=e["BUILD"].strip(), model=e["MODEL_NAME"],
         model_sha256=e["MODEL_SHA"], bitstream_sha256=e["BIT_SHA"], pl_clk_mhz=e["PL_CLK_MHZ"],
         threads=int(e["THREADS"]), nproc=int(e["NPROC"]), scaling_cur_freq_khz=int(e["CUR_KHZ"]),
         script_wall_s=int(e["WALL"]))
r["conditions"] = c
json.dump(r, open(out, "w"), indent=2)
q, p = r["quality"], r["performance"]
# decode_tok_s is the grader's figure: bench/report.py throughput() uses decode_tok_s and falls back
# to the wall-clock rate when the server's timings are missing. decode_tok_s_wall is kept as well.
row = dict(stamp=e["STAMP"], **c, score=q["score_100"], errors=q["errors"],
           decode_tok_s=p.get("decode_tok_s") or p.get("decode_tok_s_wall"),
           decode_tok_s_wall=p.get("decode_tok_s_wall"), prefill_tok_s=p["prefill_tok_s"],
           load_s=p["load_s"], peak_rss_mb=p["peak_rss_mb"], benchmark_wall_s=p["wall_clock_s"], json=out)
row.pop("build")
new = not os.path.exists(csv_path)
with open(csv_path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row))
    if new:
        w.writeheader()
    w.writerow(row)
print("run_bench: %s mode, score %s, decode %s tok/s -> %s" % (e["MODE"], row["score"], row["decode_tok_s"], out))
EOF
