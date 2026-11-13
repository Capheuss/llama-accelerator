#!/bin/sh
# Put the Ultra96 in a measurement mode, or report which one it is in (#2).
#   board_mode.sh full   4 cores online, CPU clock pinned to ~1.2 GHz
#   board_mode.sh mrd    CPUs 1-3 offline, CPU 0 pinned to ~300 MHz (the MRD target)
#   board_mode.sh show   print the state and a "mode:" line (full, mrd or other)
# full and mrd need root (sudo) and exit non-zero if the board did not end up in that mode.
# Override the clock targets with FULL_KHZ / MRD_KHZ; the nearest available step at or below is used.
set -eu

CPU=/sys/devices/system/cpu
FREQ=$CPU/cpu0/cpufreq
FULL_KHZ=${FULL_KHZ:-1200000}
MRD_KHZ=${MRD_KHZ:-300000}

cur_khz() { cat $FREQ/scaling_cur_freq; }

# Reads the state once so "show" and the checks agree.
detect() {
    online=$(cat $CPU/online)
    khz=$(cur_khz)
    if [ "$online" = "0-3" ] && [ "$khz" -ge $((FULL_KHZ * 9 / 10)) ]; then
        echo full
    elif [ "$online" = "0" ] && [ "$khz" -le $((MRD_KHZ * 11 / 10)) ]; then
        echo mrd
    else
        echo other
    fi
}

# Largest available step <= target (+1%, since the table lists 1199999 for "1.2 GHz").
pick_khz() {
    best=
    for f in $(cat $FREQ/scaling_available_frequencies); do
        if [ "$f" -le $(($1 * 101 / 100)) ] && { [ -z "$best" ] || [ "$f" -gt "$best" ]; }; then best=$f; fi
    done
    [ -n "$best" ] || { echo "board_mode: no CPU frequency step at or below $1 kHz" >&2; exit 1; }
    echo "$best"
}

set_khz() {
    lowest=$(tr ' ' '\n' < $FREQ/scaling_available_frequencies | grep . | sort -n | head -1)
    # min first, then max, then min: valid order whether the clock goes up or down.
    echo "$lowest" > $FREQ/scaling_min_freq
    echo "$1" > $FREQ/scaling_max_freq
    echo "$1" > $FREQ/scaling_min_freq
}

set_cores() {
    for n in 1 2 3; do echo "$1" > $CPU/cpu$n/online; done
}

show() {
    echo "online: $(cat $CPU/online)"
    echo "nproc: $(nproc)"
    echo "scaling_cur_freq: $(cur_khz)"
    echo "scaling_min_freq: $(cat $FREQ/scaling_min_freq)"
    echo "scaling_max_freq: $(cat $FREQ/scaling_max_freq)"
    echo "governor: $(cat $FREQ/scaling_governor)"
    echo "mode: $(detect)"
}

case "${1:-}" in
    show) show ;;
    full|mrd)
        [ "$(id -u)" -eq 0 ] || { echo "board_mode: run with sudo" >&2; exit 1; }
        if [ "$1" = full ]; then
            set_cores 1; set_khz "$(pick_khz "$FULL_KHZ")"
        else
            set_cores 0; set_khz "$(pick_khz "$MRD_KHZ")"
        fi
        sleep 1 # let the clock settle before reading it back
        show
        [ "$(detect)" = "$1" ] || { echo "board_mode: board is NOT in $1 mode" >&2; exit 1; }
        ;;
    *) echo "usage: $0 full|mrd|show" >&2; exit 2 ;;
esac
