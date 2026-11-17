#!/bin/bash
# #16: run ddr_test on the Ultra96 against a ddr_reader bitstream, in the grader's order.
#   sudo ./ddr_board_test.sh <design.bit> [ddr_test options]
# Needs, in this script's directory: ddr_test (make ARM=1), soc_accel.ko and soc_accel.dtbo (#64),
# and #8's load_overlay.sh, restore_overlay.sh, ps_check.py with hls_macc.bit/.hwh (the idle design);
# board_mode.sh (#2) to record the CPU mode. The design's .hwh must sit next to its .bit.
# Steps: load the bitstream with PYNQ (which sets the PL clock from the .hwh, then ps_check.py checks
# the PS against the .hwh: clocks and HP port widths), insmod, apply the overlay, run ddr_test with
# the PL clock PYNQ reported, then remove the module and overlay and put the board back on the idle
# hls_macc design, whatever happened.
# Loads a bitstream and a kernel module on the shared board: announce it first. Refuses to start while
# soc_accel is loaded or a llama or qemu process runs. Writes ddr_board_test-<time>.log here and
# appends the results to ddr_bandwidth.csv here.
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
[ $# -ge 1 ] || { echo "usage: sudo $0 <design.bit> [ddr_test options]"; exit 2; }
bit=$(realpath "$1" 2>/dev/null) || { echo "no bitstream $1"; exit 2; }
shift
log=$here/ddr_board_test-$(date +%Y%m%d-%H%M%S).log
exec > >(tee "$log") 2>&1
tee_pid=$!
CFG=/sys/kernel/config/device-tree/overlays
OV=$CFG/soc_accel
loaded() { lsmod | grep -q '^soc_accel '; }

cleanup() {
    echo; echo "== cleanup"
    loaded && { rmmod soc_accel && echo "rmmod soc_accel" || echo "FAIL: rmmod soc_accel"; }
    [ -d "$OV" ] && { rmdir "$OV" && echo "overlay removed" || echo "FAIL: overlay removal"; }
    ./restore_overlay.sh > /dev/null 2>&1 && echo "restored the idle hls_macc design" || echo "FAIL: restore_overlay.sh"
    [ -n "${SUDO_USER:-}" ] && chown "$SUDO_USER": "$log" ddr_bandwidth.csv 2>/dev/null
    exec >&- 2>&-
    wait "$tee_pid"
}

echo "== $(date -u +%FT%TZ) on $(hostname), kernel $(uname -r)"
for f in ddr_test soc_accel.ko soc_accel.dtbo load_overlay.sh restore_overlay.sh ps_check.py board_mode.sh \
         hls_macc.bit hls_macc.hwh "$bit" "${bit%.bit}.hwh"; do
    [ -f "$f" ] || { echo "FAIL: missing $f"; exit 2; }
done
loaded && { echo "FAIL: soc_accel is already loaded"; exit 2; }
[ -d "$OV" ] && { echo "FAIL: overlay $OV is already applied"; exit 2; }
busy=$(pgrep -l 'llama|qemu' || true)
[ -z "$busy" ] || { echo "FAIL: the board is busy:"; echo "$busy"; exit 3; }
mode=$(sh ./board_mode.sh show | awk '/^mode:/ { print $2 }')
echo "board mode ${mode:-unknown}: CPUs online $(cat /sys/devices/system/cpu/online), cpu0 at $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) kHz"
sha256sum "$bit" "${bit%.bit}.hwh" ddr_test soc_accel.ko soc_accel.dtbo
trap cleanup EXIT

echo; echo "== load $(basename "$bit")"
./load_overlay.sh "$bit" | grep -E 'PL clocks|load_overlay:|FAIL' || true
grep -q 'load_overlay: PASS' load_overlay.log || { echo "FAIL: bitstream load or ps_check.py (load_overlay.log)"; exit 1; }
mhz=$(sed -n 's/.*pl_clk0 \([0-9.]*\) MHz.*/\1/p' load_overlay.log | head -1)
[ -n "$mhz" ] || { echo "FAIL: no PL clock 0 in load_overlay.log"; exit 1; }

echo; echo "== driver"
insmod ./soc_accel.ko || { echo "FAIL: insmod"; exit 1; }
mkdir "$OV" && cat soc_accel.dtbo > "$OV/dtbo"
[ "$(cat "$OV/status" 2>/dev/null)" = applied ] || { echo "FAIL: overlay not applied"; exit 1; }
for _ in 1 2 3 4 5 6 7 8 9 10; do [ -c /dev/soc_accel ] && break; sleep 0.2; done
[ -c /dev/soc_accel ] || { echo "FAIL: no /dev/soc_accel"; exit 1; }
echo "soc_accel loaded, /dev/soc_accel present, CmaFree $(awk '$1 == "CmaFree:" { print $2 " kB" }' /proc/meminfo)"

label="$(basename "${bit%.bit}") ${mode:-unknown}"
echo; echo "== ddr_test --mhz $mhz --csv ddr_bandwidth.csv --label '$label' $*"
./ddr_test --mhz "$mhz" --csv ddr_bandwidth.csv --label "$label" "$@"
rc=$?
echo "ddr_test exit $rc"
exit $rc
