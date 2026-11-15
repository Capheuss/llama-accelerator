#!/bin/sh
# Greedy transcript with the HAL off, on and in validate mode must be identical (#13). Host or board.
#   hal_transcript_test.sh <llama-cli> <model.gguf> [N_TOKENS=16]
# The binary must be built with -DGGML_SOC_ACCEL=ON. SOC_ACCEL_BACKEND is passed through; EXPECT_ACCEL=0 expects the CPU fallback. Logs go under $OUT_DIR (default logs/).
set -eu

[ $# -ge 2 ] || { echo "usage: $0 <llama-cli> <model.gguf> [N_TOKENS]" >&2; exit 2; }
CLI=$1; MODEL=$2; N=${3:-16}
OUT_DIR=${OUT_DIR:-logs}
PROMPT=${PROMPT:-"Once upon a time"}
mkdir -p "$OUT_DIR"

run() { # mode
    log=$OUT_DIR/hal-transcript-$1
    SOC_ACCEL=$1 "$CLI" -m "$MODEL" -p "$PROMPT" -n "$N" --temp 0 --seed 1 -t 1 -st --no-warmup < /dev/null > "$log.txt" 2> "$log.err"
    # reply only: between the echoed prompt and the timing line
    awk '/^> /{f=1;next} /^\[ Prompt:/{f=0} f' "$log.txt" > "$log.reply"
    [ -s "$log.reply" ] || { echo "hal_transcript_test: no reply in $log.txt" >&2; exit 1; }
}
run off; run on; run validate

fail=0
for m in on validate; do
    cmp -s "$OUT_DIR/hal-transcript-off.reply" "$OUT_DIR/hal-transcript-$m.reply" || { echo "FAIL: $m transcript differs from off"; fail=1; }
done
if [ "${EXPECT_ACCEL:-1}" = 1 ]; then
    grep -aq 'soc_accel: .*jobs=[1-9]' "$OUT_DIR/hal-transcript-on.err" || { echo "FAIL: HAL ran no jobs (built without GGML_SOC_ACCEL?)"; fail=1; }
    grep -aq 'soc_accel: .*bad_rows=0$' "$OUT_DIR/hal-transcript-validate.err" || { echo "FAIL: validate mode reported bad rows or no counters"; fail=1; }
    grep -aq 'validated_rows=[1-9]' "$OUT_DIR/hal-transcript-validate.err" || { echo "FAIL: validate mode checked no rows"; fail=1; }
else
    # accelerator absent: the HAL must fall back to the CPU and run no jobs
    ! grep -aq 'soc_accel: .*jobs=[1-9]' "$OUT_DIR/hal-transcript-on.err" || { echo "FAIL: HAL ran jobs with no accelerator"; fail=1; }
    grep -aq 'unavailable, running on the CPU' "$OUT_DIR/hal-transcript-on.err" || { echo "FAIL: no fallback message"; fail=1; }
fi
[ $fail -eq 0 ] && echo "hal_transcript_test: OK ($(grep -ao 'soc_accel: backend.*' "$OUT_DIR/hal-transcript-on.err" || echo 'no accelerator, CPU fallback'))"
exit $fail
