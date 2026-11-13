#!/bin/sh
# Deterministic decode: llama-cli, fixed prompt, greedy, seed 1, N tokens (#2; method of Lab3/validate_lab3.py).
#   decode_test.sh full|mrd <model.gguf> [N_TOKENS=32]
# Refuses to run unless the board is already in the requested mode (board_mode.sh), and records it in the log name.
# Saves the full transcript under $OUT_DIR, prints prompt and decode tok/s and the SHA-256 of
# the generated text. Set EXPECT_SHA to a previous hash to fail (exit 1) when the text differs.
# Environment: CLI (llama-cli binary), OUT_DIR (logs), THREADS (default nproc),
# PROMPT (default below), EXPECT_SHA.
set -eu

[ $# -ge 2 ] || { echo "usage: $0 full|mrd <model.gguf> [N_TOKENS]" >&2; exit 2; }
MODE=$1; MODEL=$2; N=${3:-32}
case "$MODE" in full|mrd) ;; *) echo "mode must be full or mrd" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
now_mode() { "$HERE/board_mode.sh" show | sed -n 's/^mode: //p'; }
[ "$(now_mode)" = "$MODE" ] || { echo "decode_test: board is in '$(now_mode)' mode, not $MODE. Run: sudo $HERE/board_mode.sh $MODE" >&2; exit 1; }
CLI=${CLI:-$HOME/llama-bin/llama-cli}
OUT_DIR=${OUT_DIR:-logs}
THREADS=${THREADS:-$(nproc)}
PROMPT=${PROMPT:-"The three primary colors are"}
mkdir -p "$OUT_DIR"

STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUT_DIR/$STAMP-decode-$MODE-$(basename "$MODEL" .gguf)
"$CLI" -m "$MODEL" -p "$PROMPT" -n "$N" --temp 0 --seed 1 -t "$THREADS" -st --no-warmup \
    > "$LOG.txt" 2> "$LOG.err"

[ "$(now_mode)" = "$MODE" ] || { echo "decode_test: board mode changed during the run, discard $LOG.txt" >&2; exit 3; }
# This llama-cli prints a banner, echoes "> <prompt>", then the reply, then "[ Prompt: X t/s | Generation: Y t/s ]".
# Hash only the reply, so the banner (build, timing) cannot change the hash.
awk '/^> /{f=1;next} /^\[ Prompt:/{f=0} f' "$LOG.txt" > "$LOG.reply"
rate() { grep -a '^\[ Prompt:' "$LOG.txt" | sed -n "s/.*$1: \([0-9.]*\) t\/s.*/\1/p" | tail -1; }
PROMPT_RATE=$(rate Prompt); DECODE_RATE=$(rate Generation)
# An empty reply would hash to e3b0c442... and match every later failure, so refuse it.
[ -s "$LOG.reply" ] || { echo "decode_test: no reply found in $LOG.txt (llama-cli crashed or its output format changed)" >&2; exit 1; }
[ -n "$PROMPT_RATE" ] && [ -n "$DECODE_RATE" ] || { echo "decode_test: no '[ Prompt: ... | Generation: ... ]' line in $LOG.txt" >&2; exit 1; }
SHA=$(sha256sum < "$LOG.reply" | cut -d' ' -f1)
echo "mode: $MODE"
echo "prompt tok/s: $PROMPT_RATE"
echo "decode tok/s: $DECODE_RATE"
echo "text sha256: $SHA"
echo "transcript: $LOG.txt (reply: $LOG.reply, stderr: $LOG.err)"
[ -z "${EXPECT_SHA:-}" ] || [ "$SHA" = "$EXPECT_SHA" ] || { echo "decode_test: text differs from EXPECT_SHA" >&2; exit 1; }
