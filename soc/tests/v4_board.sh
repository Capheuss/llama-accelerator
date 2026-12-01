#!/bin/bash
# #125: the v4 A16Q4 bitstreams on the board, in MRD mode, from a directory staged like #119's
# (cpu_profile_board.sh's files, with its bitstream taken from BIT) plus:
#   llama_accel_v4_A16Q4.bit/.hwh/.build.txt      A+B+C (weight reader on HP1, sinks, folded conversions)
#   llama_accel_v4_A16Q4_kv8.bit/.hwh/.build.txt  the same with the A8 KV cache (HW_CAPS KV8)
#   accel_test from this branch (compares A8 KV records when the device reports KV8)
#   runs/long/run.txt: 512 tokens (#104's three prompts back to back, repeated), positions 0 .. 511
# For each bitstream (BITS, default both):
#   1. accel_board_test.sh --engine over runs/long, 512 tokens, each job three times: bit exact in every logit and
#      KV record, and the engine's time per token against position (v3: 650.3 us + 0.666 us x position)
#   2. cpu_profile_board.sh STEPS="hal base" BIT=<it>: the HAL in grader order (validate and on mode), then
#      benchmark.py (MRD, llama-server -t 1) with the staged llama build
#   sudo ./v4_board.sh      then watch:  tail -f <this directory>/v4_board-*.log
# Leave the board alone while it runs (an SSH login costs the one MRD core ~1.2 s; #119).
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
stamp=$(date +%Y%m%d-%H%M%S)
log=$here/v4_board-$stamp.log
exec > >(tee "$log") 2>&1
BITS=${BITS:-"llama_accel_v4_A16Q4.bit llama_accel_v4_A16Q4_kv8.bit"}
MODEL=${MODEL:-gen-L2nm-ow8-QAT-Q4_0.gguf}
sha256sum -c --quiet SHA256SUMS || { echo "FAIL: staged files differ from SHA256SUMS"; exit 2; }
echo "== $(date -u +%FT%TZ) v4 board run, commit $(cat COMMIT), model $MODEL, bitstreams: $BITS"
rc=0
for b in $BITS; do
    echo; echo "######## $b: engine, 512 positions"
    grep -E 'commit|timing|masters|bit sha256' "${b%.bit}.build.txt"
    ./accel_board_test.sh "$here/$b" --core A16Q4 --cached --settle-us 2000 --repeat-token 2 --engine "$here/$MODEL" \
        "$here/runs/long" --tokens 512 | grep -E '^(engine|RESULT|FAIL|accel_test exit|probe)' | grep -vE '^FAIL token'
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
    echo; echo "######## $b: HAL and benchmark (cpu_profile_board.sh STEPS=\"hal base\")"
    BIT=$b MODEL=$MODEL STEPS="hal base" ./cpu_profile_board.sh | grep -E 'decode_tok_s|score|RESULT|FAIL|validated|bad_tokens|tok/s'
    [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
done
echo; echo "== done $(date -u +%FT%TZ), rc $rc; per-token lines in accel_board_test-*.log, benchmarks in cpu_profile-*.log"
exit $rc
