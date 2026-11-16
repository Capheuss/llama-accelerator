#!/bin/sh
# HAL transcript test on the Ultra96 (#13). Manual: run it from koopa, where `ssh ultra96` works.
#   BOARD_FREE=1 hal_board_test.sh <llama-cli (aarch64, -DGGML_SOC_ACCEL=ON)> <model.gguf> [N_TOKENS=16]
# Copies the binary, the model and hal_transcript_test.sh into ~/hal-test-$USER on the board and runs
# the test there (stock path vs HAL on vs HAL validate), then fetches the logs into $OUT_DIR (default logs/).
# It changes nothing else on the shared board: no bitstream, no module, no CPU mode, no reboot. It refuses to
# start while another llama process is running there. Until the bitstream and driver exist (#17, #64, #19) it runs
# the HAL with the model backend, which checks the plumbing on the real A53; set SOC_ACCEL_BACKEND=device for the device run.
# BOARD_FREE=1 is you saying nobody is using the board: ask in the team channel first.
set -eu

[ $# -ge 2 ] || { echo "usage: BOARD_FREE=1 $0 <llama-cli> <model.gguf> [N_TOKENS]" >&2; exit 2; }
[ "${BOARD_FREE:-}" = 1 ] || { echo "hal_board_test: the board is shared; check nobody is using it, then set BOARD_FREE=1" >&2; exit 2; }
CLI=$1; MODEL=$2; N=${3:-16}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT_DIR=${OUT_DIR:-logs}
BOARD=${BOARD:-ultra96}
DIR=hal-test-$(id -un)
BACKEND=${SOC_ACCEL_BACKEND:-model}
mkdir -p "$OUT_DIR"

busy=$(ssh "$BOARD" 'pgrep -l "llama|qemu" || true')
[ -z "$busy" ] || { echo "hal_board_test: board is busy:"; echo "$busy"; exit 3; }
echo "board: $(ssh "$BOARD" 'uname -n; nproc; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')"

ssh "$BOARD" "mkdir -p $DIR"
scp -q "$CLI" "$BOARD:$DIR/llama-cli"
scp -q "$MODEL" "$BOARD:$DIR/model.gguf"
scp -q "$HERE/hal_transcript_test.sh" "$BOARD:$DIR/"
rc=0
ssh "$BOARD" "cd $DIR && chmod +x llama-cli && OUT_DIR=logs SOC_ACCEL_BACKEND=$BACKEND sh ./hal_transcript_test.sh ./llama-cli ./model.gguf $N" || rc=$?
scp -q "$BOARD:$DIR/logs/hal-transcript-*" "$OUT_DIR/" || true
echo "hal_board_test: exit $rc (backend $BACKEND), logs in $OUT_DIR"
exit $rc
