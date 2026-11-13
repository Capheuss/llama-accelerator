#!/bin/sh
# Deterministic decode: llama-cli, fixed prompt, greedy, seed 1, N tokens (#2; method of Lab3/validate_lab3.py).
#   decode_test.sh <model.gguf> [N_TOKENS=32]
# Saves the full transcript under $OUT_DIR, prints prompt and decode tok/s and the SHA-256 of
# the generated text. Set EXPECT_SHA to a previous hash to fail (exit 1) when the text differs.
# Environment: CLI (llama-cli binary), OUT_DIR (logs), THREADS (default nproc),
# PROMPT (default below), EXPECT_SHA.
set -eu

[ $# -ge 1 ] || { echo "usage: $0 <model.gguf> [N_TOKENS]" >&2; exit 2; }
MODEL=$1; N=${2:-32}
CLI=${CLI:-$HOME/llama-bin/llama-cli}
OUT_DIR=${OUT_DIR:-logs}
THREADS=${THREADS:-$(nproc)}
PROMPT=${PROMPT:-"The three primary colors are"}
mkdir -p "$OUT_DIR"

STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$OUT_DIR/$STAMP-decode-$(basename "$MODEL" .gguf)
"$CLI" -m "$MODEL" -p "$PROMPT" -n "$N" --temp 0 --seed 1 -t "$THREADS" -no-cnv --no-warmup \
    --no-display-prompt > "$LOG.txt" 2> "$LOG.err"

SHA=$(sha256sum "$LOG.txt" | cut -d' ' -f1)
rate() { sed -n "s/.*$1 time = .*, *\([0-9.]*\) tokens per second.*/\1/p" "$LOG.err" | tail -1; }
echo "prompt tok/s: $(rate 'prompt eval')"
echo "decode tok/s: $(rate '        eval')"
echo "text sha256: $SHA"
echo "transcript: $LOG.txt (timings: $LOG.err)"
[ -z "${EXPECT_SHA:-}" ] || [ "$SHA" = "$EXPECT_SHA" ] || { echo "decode_test: text differs from EXPECT_SHA" >&2; exit 1; }
