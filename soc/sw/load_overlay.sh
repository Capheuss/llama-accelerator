#!/bin/bash
# #8: load a bitstream at run time the way the grader does, then check the PS against its .hwh.
#   sudo ./load_overlay.sh <design.bit>
# The .hwh of the same basename must sit next to the .bit, and ps_check.py next to this script.
# Loads with PYNQ's Overlay, which programs the PL through the FPGA manager and then sets the PL
# clock divisors and AXI port widths from the .hwh (soc/sw/BRINGUP.md section 3). Prints both
# hashes, the FPGA manager state and the PL clocks, then runs ps_check.py on the .hwh.
# Loads a bitstream on the shared board: announce it first. Safe to repeat; each load replaces the
# previous design. Writes load_overlay.log and load_overlay_regs.json into $LOAD_OVERLAY_OUT
# (default: next to this script), owned by the user who ran sudo.
# Exit status: 0 loaded and checked, 1 load or check failed, 2 usage.
set -u
here=$(cd "$(dirname "$0")" && pwd)
[ $# -eq 1 ] || { echo "usage: sudo $0 <design.bit>"; exit 2; }
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
out=${LOAD_OVERLAY_OUT:-$here}
mkdir -p "$out" || exit 2
log=$out/load_overlay.log
regs=$out/load_overlay_regs.json
exec > >(tee "$log") 2>&1
tee_pid=$!
finish() {
    # Hand the outputs back to the sudo user, then let tee write its last lines before exiting.
    [ -n "${SUDO_USER:-}" ] && chown "$SUDO_USER": "$log" "$regs" 2>/dev/null
    exec >&- 2>&-
    wait "$tee_pid"
}
trap finish EXIT
bit=$(realpath "$1" 2>/dev/null) && [ -f "$bit" ] || { echo "FAIL: no bitstream $1"; exit 2; }
hwh=${bit%.bit}.hwh
[ "$bit" != "$hwh" ] && [ -f "$hwh" ] || { echo "FAIL: need ${bit%.bit}.hwh next to the .bit"; exit 2; }
[ -f "$here/ps_check.py" ] || { echo "FAIL: no ps_check.py in $here"; exit 2; }
fpga=/sys/class/fpga_manager/fpga0/state

echo "== $(date -u +%FT%TZ) on $(hostname), kernel $(uname -r)"
sha256sum "$bit" "$hwh"
echo "fpga_manager before: $(cat $fpga)"

# PYNQ needs the login environment under sudo: XRT location, board name, venv (BRINGUP.md 2.2).
set +u
source /etc/profile.d/xrt_setup.sh
source /etc/profile.d/boardname.sh
source /etc/profile.d/pynq_venv.sh
set -u

echo; echo "== load"
python3 - "$bit" <<'PY'
import sys
import time
from pynq import Clocks, Overlay
t0 = time.time()
ol = Overlay(sys.argv[1])
print(f"Overlay loaded in {time.time() - t0:.2f} s; IP blocks: {sorted(ol.ip_dict)}")
print("PL clocks (PYNQ): " + ", ".join(f"pl_clk{i} {getattr(Clocks, f'fclk{i}_mhz'):.3f} MHz" for i in range(4)))
PY
load_rc=$?
state=$(cat $fpga)
echo "fpga_manager after: $state"
if [ $load_rc -ne 0 ] || [ "$state" != operating ]; then
    echo "FAIL: load (python exit $load_rc, fpga_manager $state)"
    exit 1
fi

echo; echo "== check (ps_check.py)"
python3 "$here/ps_check.py" "$hwh" --dump "$regs"
check_rc=$?

echo; echo "== result"
if [ $check_rc -eq 0 ]; then
    echo "load_overlay: PASS, $(basename "$bit") loaded and the PS matches its .hwh"
else
    echo "load_overlay: FAIL, ps_check exit $check_rc"
    exit 1
fi
