#!/bin/bash
# #6: tutorial driver and example on the board, using PYNQ's device-tree node for the PL.
#   sudo ./hls_macc_driver_test.sh
# Needs fpga_drv.ko and example in this directory (see BRINGUP.md), and hls_macc.bit/.hwh plus
# hls_macc_load_test.sh in ../overlay. Loads a bitstream and a kernel module on the shared board.
# The PL node a0000000.fabric is moved from uio_pdrv_genirq to fpga_drv for the test and put back
# on exit, whatever happens. Writes hls_macc_driver_test.log next to itself.
set -u
cd "$(dirname "$0")"
exec > >(tee hls_macc_driver_test.log) 2>&1
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
NODE=a0000000.fabric
DEV=/sys/bus/platform/devices/$NODE
UIO=/sys/bus/platform/drivers/uio_pdrv_genirq
irq_count() { awk '$1 == "53:" { print $2 + $3 + $4 + $5 }' /proc/interrupts; }
section() { echo; echo "== $*"; }

restore() {
    section "restore"
    lsmod | grep -q '^fpga_drv' && rmmod fpga_drv && echo "rmmod fpga_drv: ok"
    echo > "$DEV/driver_override"
    [ -e "$DEV/driver" ] || echo "$NODE" > "$UIO/bind"
    echo "$NODE driver: $(basename "$(readlink "$DEV/driver")") (override: $(cat "$DEV/driver_override"))"
    echo "uio4 name: $(cat /sys/class/uio/uio4/name 2>/dev/null || echo missing)"
    lsmod | grep -E '^fpga_drv' || echo "fpga_drv not loaded"
}

echo "== $(date -u +%FT%TZ) on $(hostname), kernel $(uname -r)"
sha256sum fpga_drv.ko example
echo "module vermagic: $(modinfo -F vermagic ./fpga_drv.ko)"
echo "$NODE driver before: $(basename "$(readlink "$DEV/driver")")"
grep -E '^ *53:' /proc/interrupts

section "load the bitstream (hls_macc_load_test.sh)"
(cd ../overlay && ./hls_macc_load_test.sh) | grep -E "Overlay loaded|MAC test|fpga_manager after" || { echo "FAIL: bitstream load"; exit 1; }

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
