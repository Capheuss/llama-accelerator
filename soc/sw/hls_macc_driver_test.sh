#!/bin/bash
# #6: tutorial driver and example on the board, using PYNQ's device-tree node for the PL.
#   sudo ./hls_macc_driver_test.sh
# Needs, all in this script's directory (BRINGUP.md 2.4 has the staging commands):
#   hls_macc_load_test.sh, hls_macc.bit, hls_macc.hwh, fpga_drv.ko (built for this kernel), example
# Loads a bitstream and a kernel module on the shared board. Every input is checked before the
# board is touched. The PL node a0000000.fabric is moved from uio_pdrv_genirq to fpga_drv for the
# test and put back on exit; if that fails, it says RESTORE FAILED and exits 3.
# Writes hls_macc_driver_test.log next to itself.
set -u
cd "$(dirname "$0")"
exec > >(tee hls_macc_driver_test.log) 2>&1
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
NODE=a0000000.fabric
DEV=/sys/bus/platform/devices/$NODE
UIO=/sys/bus/platform/drivers/uio_pdrv_genirq
irq_count() { awk '$1 == "53:" { print $2 + $3 + $4 + $5 }' /proc/interrupts; }
section() { echo; echo "== $*"; }
driver_of() { basename "$(readlink "$DEV/driver" 2>/dev/null)" 2>/dev/null; }
stop() { echo "FAIL: $*"; exit 2; }

restore() {
    local rc=$? ok=1
    section "restore"
    if lsmod | grep -q '^fpga_drv '; then
        if rmmod fpga_drv; then echo "rmmod fpga_drv: ok"; else echo "rmmod fpga_drv: FAILED"; ok=0; fi
    fi
    echo > "$DEV/driver_override"
    [ -e "$DEV/driver" ] || echo "$NODE" > "$UIO/bind"
    local drv
    drv=$(driver_of)
    echo "$NODE driver: ${drv:-none} (override: $(cat "$DEV/driver_override"))"
    echo "uio4 name: $(cat /sys/class/uio/uio4/name 2>/dev/null || echo missing)"
    lsmod | grep -E '^fpga_drv ' || echo "fpga_drv not loaded"
    if [ "$drv" != uio_pdrv_genirq ]; then
        echo "RESTORE FAILED: $NODE is on '${drv:-no driver}', not uio_pdrv_genirq."
        echo "  By hand: stop anything holding /dev/fpga, rmmod fpga_drv,"
        echo "  echo > $DEV/driver_override; echo $NODE > $UIO/bind"
        ok=0
    fi
    [ $ok -eq 1 ] || exit 3
    exit $rc
}

echo "== $(date -u +%FT%TZ) on $(hostname), kernel $(uname -r)"

section "check inputs (nothing on the board is changed yet)"
for f in hls_macc.bit hls_macc.hwh fpga_drv.ko; do [ -f "$f" ] || stop "missing $f"; done
for f in hls_macc_load_test.sh example; do [ -x "$f" ] || stop "missing or not executable: $f"; done
vermagic=$(modinfo -F vermagic ./fpga_drv.ko) || stop "modinfo cannot read fpga_drv.ko"
case "$vermagic" in
    "$(uname -r) "*) ;;
    *) stop "fpga_drv.ko is for '$vermagic', this kernel is $(uname -r) (build it with build_fpga_drv.sh)" ;;
esac
[ -e "$DEV" ] || stop "no $DEV on this image"
[ "$(driver_of)" = uio_pdrv_genirq ] || stop "$NODE is on '$(driver_of)', expected uio_pdrv_genirq (another test running?)"
lsmod | grep -q '^fpga_drv ' && stop "fpga_drv is already loaded"
sha256sum hls_macc.bit hls_macc.hwh fpga_drv.ko example
echo "module vermagic: $vermagic"
echo "$NODE driver before: $(driver_of)"
grep -E '^ *53:' /proc/interrupts

section "load the bitstream (hls_macc_load_test.sh)"
load=$(./hls_macc_load_test.sh); load_rc=$?
echo "$load" | grep -E "Overlay loaded|MAC test|fpga_manager after|FAIL|Error"
# Only a clean load lets the driver touch 0xA0000000: an unconfigured PL address can hang the bus.
if [ $load_rc -ne 0 ] || ! grep -qx 'MAC test: PASS' <<<"$load" ||
    ! grep -qx 'fpga_manager after: operating' <<<"$load"; then
    echo "FAIL: bitstream load (exit $load_rc; see hls_macc_load_test.log)"
    exit 1
fi

trap restore EXIT
section "move $NODE to fpga_drv and insmod"
echo "$NODE" > "$UIO/unbind"
echo fpga > "$DEV/driver_override"
mark=$(dmesg | wc -l)   # print only new kernel messages; the log is shared, never clear it
new_dmesg() { dmesg | tail -n +$((mark + 1)); }
insmod ./fpga_drv.ko || { echo "FAIL: insmod"; exit 1; }
sleep 1
new_dmesg | grep -i fpga
ls -l /dev/fpga || { echo "FAIL: no /dev/fpga"; exit 1; }
echo "$NODE driver now: $(basename "$(readlink "$DEV/driver")")"
grep -E '^ *53:' /proc/interrupts

section "run example"
fails=0
c0=$(irq_count); p0=$(awk '{print $NF}' /proc/fpga)
out1=$(timeout 10 ./example 6 7); rc1=$?
echo "$out1"
r1=$(echo "$out1" | sed -n 's/^C += A\*B is //p')
out2=$(timeout 10 ./example 3 4); rc2=$?
echo "$out2"
r2=$(echo "$out2" | sed -n 's/^C += A\*B is //p')
c1=$(irq_count); p1=$(awk '{print $NF}' /proc/fpga)
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] || { echo "FAIL: example exit $rc1 / $rc2 (124 = no interrupt within 10 s)"; fails=1; }
# example never writes accum_clr (0x30). The load test's last MAC set it to 1, and the IP keeps
# its argument registers between jobs, so every example run starts from a cleared accumulator.
[ "${r1:-}" = 42 ] && echo "run 1: 6*7 = 42 ok" || { echo "run 1: got '${r1:-}', expected 42"; fails=1; }
[ "${r2:-}" = 12 ] && echo "run 2: 3*4 = 12 ok" || { echo "run 2: got '${r2:-}', expected 12"; fails=1; }
echo "interrupts: GIC 121 / Linux 53 count $c0 -> $c1, /proc/fpga $p0 -> $p1"
[ $((c1 - c0)) -eq 2 ] && [ $((p1 - p0)) -eq 2 ] || { echo "FAIL: expected 2 interrupts"; fails=1; }
cat /proc/fpga
new_dmesg | grep -ciE "interrupt detected" | sed 's/^/dmesg interrupt lines: /'

section "result"
[ $fails -eq 0 ] && echo "driver test: PASS" || echo "driver test: FAIL"
exit $fails
