#!/bin/bash
# #75 step 3: rescopy on the Ultra96 in MRD mode (CPU 0 at 300 MHz), on soc_accel.ko's buffers.
#   sudo ./rescopy_board.sh [rescopy options]
# Needs, in this directory: rescopy (make ARM=1), soc_accel.ko and soc_accel.dtbo (#64), board_mode.sh (#2).
# Loads no bitstream: rescopy never maps the register window. Steps: MRD mode, insmod, overlay,
# rescopy on driver buffers, non-cacheable then cacheable (--civac, #77), rescopy --cached for comparison, then remove the module and overlay and
# return to full mode, whatever happened. Refuses to start while soc_accel is loaded or a llama or
# qemu process runs. Writes rescopy_board-<time>.log and appends to rescopy.csv here.
set -u
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
log=$here/rescopy_board-$(date +%Y%m%d-%H%M%S).log
exec > >(tee "$log") 2>&1
tee_pid=$!
OV=/sys/kernel/config/device-tree/overlays/soc_accel
loaded() { lsmod | grep -q '^soc_accel '; }
cleanup() {
    echo; echo "== cleanup"
    loaded && { rmmod soc_accel && echo "rmmod soc_accel" || echo "FAIL: rmmod soc_accel"; }
    [ -d "$OV" ] && { rmdir "$OV" && echo "overlay removed" || echo "FAIL: overlay removal"; }
    sh ./board_mode.sh full > /dev/null && echo "board back in full mode" || echo "FAIL: board_mode.sh full"
    [ -n "${SUDO_USER:-}" ] && chown "$SUDO_USER": "$log" rescopy.csv 2>/dev/null
    exec >&- 2>&-
    wait "$tee_pid"
}
echo "== $(date -u +%FT%TZ) on $(hostname), kernel $(uname -r)"
for f in rescopy soc_accel.ko soc_accel.dtbo board_mode.sh; do [ -f "$f" ] || { echo "FAIL: missing $f"; exit 2; }; done
loaded && { echo "FAIL: soc_accel is already loaded"; exit 2; }
[ -d "$OV" ] && { echo "FAIL: overlay is already applied"; exit 2; }
busy=$(pgrep -l 'llama|qemu' || true)
[ -z "$busy" ] || { echo "FAIL: the board is busy:"; echo "$busy"; exit 3; }
sha256sum rescopy soc_accel.ko soc_accel.dtbo
trap cleanup EXIT
sh ./board_mode.sh mrd || { echo "FAIL: could not enter MRD mode"; exit 1; }
echo "CPUs online $(cat /sys/devices/system/cpu/online), cpu0 at $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) kHz"
insmod ./soc_accel.ko || { echo "FAIL: insmod"; exit 1; }
mkdir "$OV" && cat soc_accel.dtbo > "$OV/dtbo"
for _ in 1 2 3 4 5 6 7 8 9 10; do [ -c /dev/soc_accel ] && break; sleep 0.2; done
[ -c /dev/soc_accel ] || { echo "FAIL: no /dev/soc_accel"; exit 1; }
echo; echo "== rescopy, source: soc_accel buffer (as the HAL reads results)"
./rescopy --csv rescopy.csv --label "mrd soc_accel" "$@"; rc1=$?
echo; echo "== rescopy --civac, source: cacheable soc_accel buffer with DC CIVAC (#77)"
./rescopy --civac --csv rescopy.csv --label "mrd soc_accel cacheable" "$@"; rc3=$?
echo; echo "== rescopy --cached, for comparison"
./rescopy --cached --csv rescopy.csv --label "mrd cached" "$@"; rc2=$?
echo "rescopy exit $rc1 / $rc3 / $rc2"
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] && [ $rc3 -eq 0 ]
