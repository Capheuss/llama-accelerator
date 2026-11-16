#!/bin/bash
# #8: put the board back on the team's idle design after a test.
#   sudo ./restore_overlay.sh [design.bit]
# There is no "unload": the FPGA manager can only replace a full bitstream, and PYNQ has no base
# overlay for the Ultra96 on this image (only sensors96b, which drives the mezzanine UARTs). So
# "restore" loads a known idle design with load_overlay.sh and checks the PS against it. The
# default is hls_macc.bit, the committed tutorial design: one MAC at 0xA0000000, PL clock 0 at
# 100 MHz, every AXI port 128 bit. It is not the submission's bitstream (submission.json points at
# llama_accel.bit since #17). It is looked for next to this script, then in ../overlay/ (a
# repository checkout). Safe to repeat.
set -u
here=$(cd "$(dirname "$0")" && pwd)
if [ $# -ge 1 ]; then
    bit=$1
elif [ -f "$here/hls_macc.bit" ]; then
    bit=$here/hls_macc.bit
else
    bit=$here/../overlay/hls_macc.bit
fi
echo "restore_overlay: loading $bit"
exec "$here/load_overlay.sh" "$bit"
