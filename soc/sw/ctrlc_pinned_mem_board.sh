#!/bin/sh
# Ctrl-C test of run_pinned_mem_board.sh (issue #11, PR #48 review). As root, next to it:
#   sudo ./ctrlc_pinned_mem_board.sh          (MB=800 by default)
# Two runs: 1. Ctrl-C about 1 s into case 1    2. Ctrl-C about 1 s into case 4 (--pool)
# Each must free, exit 130, skip the rest, and log both sysctls back at their starting values.
# Ctrl-C is sent as a terminal does: SIGINT to the whole process group of the board script
# (the script, tee and the test). Each run gets its own log; their paths go to driver.log.
set -u
cd "$(dirname "$0")"
MB=${MB:-800}
OUT=logs/driver-$(date +%Y%m%d-%H%M%S).log
mkdir -p logs

# Start the board script in its own process group, wait for a line in its output, then SIGINT
# the group after a delay. $1 = pattern, $2 = delay (s), $3 = name.
interrupt_run() {
    pat=$1
    delay=$2
    name=$3
    tmp=logs/$name.out
    : > "$tmp"
    # A background job of a non-interactive sh starts with SIGINT ignored, which would hide the
    # bug under test. Start the script as a terminal would: its own process group, INT and TERM
    # at their defaults (kept across exec).
    python3 -c 'import os, signal, sys
os.setpgid(0, 0)
signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' ./run_pinned_mem_board.sh "$MB" > "$tmp" 2>&1 &
    pid=$!
    pgid=$pid
    i=0
    while ! grep -q -- "$pat" "$tmp" && [ $i -lt 1200 ]; do
        sleep 0.1
        i=$((i + 1))
    done
    sleep "$delay"
    if ! grep -q -- "$pat" "$tmp"; then
        echo "$name: pattern '$pat' never appeared; not a Ctrl-C test" | tee -a "$OUT"
    fi
    echo "$name: SIGINT to process group $pgid at $(date +%T.%N | cut -c1-12)" | tee -a "$OUT"
    # dash's kill builtin takes no "--", so a negative pid fails there; killpg does not care.
    python3 -c 'import os, signal, sys; os.killpg(int(sys.argv[1]), signal.SIGINT)' "$pgid"
    wait "$pid"
    echo "$name: script exit $?" | tee -a "$OUT"
    grep -E '^=== |interrupted|exit=|RESULT|free:|-> |WARNING|^log:' "$tmp" | tee -a "$OUT"
    echo | tee -a "$OUT"
}

{
    echo "driver start $(date)"
    uptime
    free -m
    echo
} | tee -a "$OUT"

interrupt_run "^=== --mb $MB --partial" 1.0 ctrlc-case1
interrupt_run "\-\-pool" 1.0 ctrlc-case4

echo "driver log: $(pwd)/$OUT"
