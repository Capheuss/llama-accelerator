#!/bin/bash
# #16: ddr_board_test.sh over every ddr_reader bitstream here, in the board mode it is in now.
#   sudo ./ddr_sweep.sh [bitstream ...]        default: every ddr_*.bit in this directory
# Each bitstream runs once as is; ddr_b256_150.bit (or the first one given) also runs with --load
# (a CPU copy loop the whole time) and --cpu (the CPU's own read bandwidth). Results append to
# ddr_bandwidth.csv; each run writes its own ddr_board_test-<time>.log. Stops at the first failure.
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
if [ $# -gt 0 ]; then bits=("$@"); else bits=(ddr_*.bit); fi
[ -f "${bits[0]}" ] || { echo "no ddr_*.bit here"; exit 2; }
main=ddr_b256_150.bit
[ -f "$main" ] || main=${bits[0]}
for b in "${bits[@]}"; do
    echo "######## $b"
    ./ddr_board_test.sh "$b" || { echo "ddr_sweep: $b failed; stopping"; exit 1; }
done
echo "######## $main --load --cpu"
./ddr_board_test.sh "$main" --load --cpu || { echo "ddr_sweep: $main --load failed"; exit 1; }
echo "ddr_sweep: PASS (${#bits[@]} bitstreams + load and CPU run); results in $here/ddr_bandwidth.csv"
