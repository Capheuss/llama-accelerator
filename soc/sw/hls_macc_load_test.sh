#!/bin/bash
# #5: load the tutorial hls_macc bitstream with PYNQ and check the MAC through its registers.
#   copy this script, soc/overlay/hls_macc.bit and hls_macc.hwh into one directory on the board, then
#   sudo ./hls_macc_load_test.sh
# Loads a bitstream on the shared board (announce first). Writes hls_macc_load_test.log next to itself.
set -u
cd "$(dirname "$0")"
exec > >(tee hls_macc_load_test.log) 2>&1
echo "== $(date -u +%FT%TZ) on $(hostname), uid $(id -u)"
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 2; }
sha256sum hls_macc.bit hls_macc.hwh
echo "fpga_manager before: $(cat /sys/class/fpga_manager/fpga0/state)"
# PYNQ needs the same environment as a login shell: XRT location, board name, venv.
set +u   # these scripts read unset variables
source /etc/profile.d/xrt_setup.sh
source /etc/profile.d/boardname.sh
source /etc/profile.d/pynq_venv.sh
set -u
echo "XILINX_XRT=${XILINX_XRT:-unset} BOARD=${BOARD:-unset}"
python3 - <<'PY'
import time
from pynq import Overlay, Clocks
print(f"PL clock 0 before: {Clocks.fclk0_mhz:.3f} MHz")
t0 = time.time()
ol = Overlay("hls_macc.bit")
print(f"Overlay loaded in {time.time() - t0:.2f} s; IP blocks: {sorted(ol.ip_dict)}")
print(f"PL clock 0 after:  {Clocks.fclk0_mhz:.3f} MHz")
ip = ol.ip_dict["hls_macc_0"]
print(f"hls_macc_0 at {ip['phys_addr']:#x}, range {ip['addr_range']:#x}")
mac = ol.hls_macc_0.mmio
AP_CTRL, A, B, ACC, ACC_CTRL, CLR = 0x00, 0x10, 0x18, 0x20, 0x24, 0x30

def step(a, b, clr):
    mac.write(A, a & 0xFFFFFFFF)
    mac.write(B, b & 0xFFFFFFFF)
    mac.write(CLR, 1 if clr else 0)
    mac.write(AP_CTRL, 1)
    t = time.time()
    while not (mac.read(AP_CTRL) & 0x2):      # ap_done
        if time.time() - t > 1.0:
            raise SystemExit("FAIL: ap_done not seen within 1 s")
    v = mac.read(ACC)
    return v - (1 << 32) if v & 0x80000000 else v

cases = [(3, 4, True), (5, 6, False), (-7, 8, False), (100, -2, False), (2, 3, True)]
ref, fails = 0, 0
for a, b, clr in cases:
    ref = (0 if clr else ref) + a * b
    got = step(a, b, clr)
    ok = got == ref
    fails += not ok
    print(f"  a={a:5d} b={b:5d} clr={int(clr)} -> accum {got:6d} expected {ref:6d} {'ok' if ok else 'MISMATCH'}")
print("MAC test: " + ("PASS" if fails == 0 else f"FAIL ({fails} mismatches)"))
PY
rc=$?
echo "fpga_manager after: $(cat /sys/class/fpga_manager/fpga0/state)"
echo "python exit=$rc"
exit $rc
