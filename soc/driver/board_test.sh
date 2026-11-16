#!/bin/bash
# #64: on-board test of soc_accel.ko, in the grader's order, three times.
#   sudo ./board_test.sh
# Needs, in this script's directory: soc_accel.ko, soc_accel.dtbo, test_soc_accel.py, and #8's
# restore_overlay.sh, load_overlay.sh, ps_check.py with hls_macc.bit/.hwh (the idle design).
# Each cycle: load the bitstream; insmod (no device until the overlay); apply the overlay through
# configfs (as PYNQ does) and check the probe; run test_soc_accel.py --regs; check PYNQ's
# a0000000.fabric UIO node still works and sees the same registers; check rmmod is refused while the
# device is open; remove the module and the overlay (cycle 1 module first, cycles 2 and 3 overlay
# first); check nothing is left: no module, no /dev/soc_accel, no overlay, CmaFree back. Then the
# deferred-free paths with the fake_busy_ms test hook: no registers mapped (freed at once), busy at
# close (kept, then freed once idle), and rmmod while buffers are pending (waits, then frees).
# Loads a bitstream and a kernel module on the shared board: announce it first. Leaves the board on
# the idle hls_macc design with neither the module nor the overlay. Writes board_test.log here.
set -u
cd "$(dirname "$0")"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
exec > >(tee board_test.log) 2>&1
tee_pid=$!
CFG=/sys/kernel/config/device-tree/overlays
OV=$CFG/soc_accel
FABRIC=/sys/bus/platform/devices/a0000000.fabric
fails=0
fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
ok() { echo "ok    $*"; }
section() { echo; echo "== $*"; }
cma() { awk '$1 == "CmaFree:" { print $2 }' /proc/meminfo; }
loaded() { lsmod | grep -q '^soc_accel '; }
# Kernel messages since a mark. A mark is a unique line written to the kernel log, not a line count:
# once the log buffer is full (after hours of uptime) old lines drop off and a count stops moving.
kmark() { echo "board_test mark $$ $1" > /dev/kmsg; }
ksince() { dmesg | sed -n "/board_test mark $$ $1\$/,\$p"; }

cleanup() {
    [ -n "${holder:-}" ] && kill "$holder" 2>/dev/null
    loaded && rmmod soc_accel
    [ -d "$OV" ] && rmdir "$OV"
    [ -n "${SUDO_USER:-}" ] && chown "$SUDO_USER": board_test.log 2>/dev/null
    exec >&- 2>&-
    wait "$tee_pid"
}
trap cleanup EXIT

section "$(date -u +%FT%TZ) on $(hostname), kernel $(uname -r)"
for f in soc_accel.ko soc_accel.dtbo test_soc_accel.py restore_overlay.sh load_overlay.sh ps_check.py hls_macc.bit hls_macc.hwh; do
    [ -f "$f" ] || { echo "FAIL: missing $f"; exit 2; }
done
vermagic=$(modinfo -F vermagic ./soc_accel.ko)
case "$vermagic" in "$(uname -r) "*) ok "vermagic $vermagic" ;; *) echo "FAIL: vermagic $vermagic, kernel $(uname -r)"; exit 2 ;; esac
loaded && { echo "FAIL: soc_accel is already loaded"; exit 2; }
[ -d "$OV" ] && { echo "FAIL: overlay $OV already applied"; exit 2; }
[ -e /dev/soc_accel ] && { echo "FAIL: /dev/soc_accel already exists"; exit 2; }
[ -d "$CFG" ] || { echo "FAIL: no $CFG (configfs overlays)"; exit 2; }
sha256sum soc_accel.ko soc_accel.dtbo
kmark start

for cycle in 1 2 3; do
    section "cycle $cycle"
    ./restore_overlay.sh > /dev/null 2>&1 && ok "bitstream: hls_macc loaded, ps_check PASS" || { fail "bitstream load"; break; }
    cma0=$(cma)

    insmod ./soc_accel.ko && ok "insmod" || { fail "insmod"; break; }
    [ -e /dev/soc_accel ] && fail "/dev/soc_accel exists before the overlay" || ok "no device before the overlay"

    mkdir "$OV" && cat soc_accel.dtbo > "$OV/dtbo"
    status=$(cat "$OV/status" 2>/dev/null)
    [ "$status" = applied ] && ok "overlay applied" || { fail "overlay status '$status'"; break; }
    sleep 0.5
    [ -c /dev/soc_accel ] && ok "/dev/soc_accel $(stat -c '%t:%T %a' /dev/soc_accel)" || { fail "no /dev/soc_accel after the overlay"; break; }
    ksince start | grep -E "soc_accel" | tail -2

    python3 test_soc_accel.py --regs || fail "test_soc_accel.py"

    drv=$(basename "$(readlink "$FABRIC/driver" 2>/dev/null)")
    uio=$(basename "$(ls -d "$FABRIC"/uio/uio* 2>/dev/null | head -1)")
    a=$(python3 - "/dev/$uio" <<'PY'
import mmap, os, struct, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_SYNC)
m = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ, offset=0)
print(hex(struct.unpack_from("<I", m, 0x10)[0]))
PY
)
    [ "$drv" = uio_pdrv_genirq ] && [ "$a" = 0x12345678 ] \
        && ok "PYNQ's fabric node still on $drv as /dev/$uio, and reads A = $a written through soc_accel" \
        || fail "fabric node: driver '$drv', /dev/$uio reads A = '$a'"

    python3 -c "import os, time; fd = os.open('/dev/soc_accel', os.O_RDWR); time.sleep(30)" &
    holder=$!
    sleep 1
    rmmod soc_accel 2>/dev/null && fail "rmmod succeeded while the device was open" || ok "rmmod refused while the device is open"
    kill "$holder"; wait "$holder" 2>/dev/null; holder=

    if [ $cycle -eq 1 ]; then
        rmmod soc_accel && ok "rmmod (module first)" || fail "rmmod"
        rmdir "$OV" && ok "overlay removed" || fail "overlay removal"
    else
        rmdir "$OV" && ok "overlay removed (overlay first)" || fail "overlay removal"
        [ -e /dev/soc_accel ] && fail "/dev/soc_accel still there after the overlay went" || ok "device gone with the overlay"
        rmmod soc_accel && ok "rmmod" || fail "rmmod"
    fi
    sleep 0.5
    cma1=$(cma)
    ! loaded && [ ! -e /dev/soc_accel ] && [ ! -d "$OV" ] && ok "nothing left: no module, no device, no overlay" || fail "something left behind"
    [ "$cma1" -ge $((cma0 - 16384)) ] && ok "CmaFree $cma1 kB (cycle start $cma0 kB)" || fail "CmaFree $cma1 kB, was $cma0 kB"
done

section "deferred free: buffers stay allocated while the IP is busy at close (fake_busy_ms)"
./restore_overlay.sh > /dev/null 2>&1 && insmod ./soc_accel.ko && mkdir "$OV" && cat soc_accel.dtbo > "$OV/dtbo" && sleep 0.5
if [ -c /dev/soc_accel ]; then
    P=/sys/module/soc_accel/parameters/fake_busy_ms
    use() {   # use <map regs: 0|1>: open, allocate 64 MiB, optionally map the registers, close
        python3 - "$1" <<'PY'
import fcntl, mmap, os, struct, sys
fd = os.open("/dev/soc_accel", os.O_RDWR)
req = bytearray(struct.pack("QQQII", 64 << 20, 0, 0, 0, 0))
fcntl.ioctl(fd, (3 << 30) | (32 << 16) | (0xA7 << 8) | 2, req, True)
if sys.argv[1] == "1":
    mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ, offset=1 << 40).close()
os.close(fd)
PY
    }
    kmark d1
    echo 300 > $P; use 0; sleep 0.1
    ksince d1 | grep -q "freed 1 buffers, 64 MiB" \
        && ok "registers never mapped: freed at once, the driver did not read AP_CTRL" || fail "no-registers case"
    kmark d2; c0=$(cma)
    use 1; sleep 0.1; c1=$(cma)
    ksince d2 | grep -q "IP busy at close: keeping 1 buffers" && [ "$c1" -le $((c0 - 60000)) ] \
        && ok "busy at close: buffers kept (CmaFree $c0 -> $c1 kB)" || fail "busy at close: not kept (CmaFree $c0 -> $c1 kB)"
    sleep 0.6; c2=$(cma)
    ksince d2 | grep -q "IP idle after .* ms: freed 1 buffers, 64 MiB" && [ "$c2" -ge $((c1 + 60000)) ] \
        && ok "freed once idle: $(ksince d2 | grep -o 'IP idle after [0-9]* ms') (CmaFree $c2 kB)" || fail "not freed after idle"
    echo 1000 > $P; kmark d3; c0=$(cma)
    use 1; t0=$(date +%s.%N); rmmod soc_accel; t1=$(date +%s.%N); sleep 0.2; c1=$(cma)
    ksince d3 | grep -q "IP idle after .* ms: freed 1 buffers, 64 MiB" && ! loaded && [ "$c1" -ge $((c0 - 16384)) ] \
        && ok "rmmod while pending: waited $(python3 -c "print(f'{$t1 - $t0:.2f}')") s for idle, then freed (CmaFree $c0 -> $c1 kB)" \
        || fail "rmmod while pending (CmaFree $c0 -> $c1 kB)"
    ksince d3 | grep -q "leaving" && fail "a buffer was leaked" || ok "nothing leaked"
else
    fail "deferred-free setup: no /dev/soc_accel"
fi
loaded && rmmod soc_accel
[ -d "$OV" ] && rmdir "$OV"

section "kernel log"
ksince start | grep -i -E "soc_accel|cma|overlay|bug|oops|warn" | tail -30
section "result"
[ $fails -eq 0 ] && echo "board_test: PASS (3 cycles, deferred free)" || echo "board_test: FAIL ($fails)"
exit $fails
