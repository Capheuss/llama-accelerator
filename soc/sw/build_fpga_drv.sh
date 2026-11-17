#!/bin/bash
# #6: cross-build the tutorial driver fpga_drv.ko on an LRC host for the team board's kernel.
#
#   soc/sw/build_fpga_drv.sh [BOARD_DEMO_DIR]
#
# The board's /lib/modules/<release>/build is an unprepared header tree (no generated arm64
# headers, no fixdep or modpost), so modules cannot be built on the board without running
# modules_prepare as root in a system directory. The course tree (plnx_kernel) is a different
# release (5.15.36-xilinx-v2022.2) and its modules are refused. Instead this copies the board's tree
# once to scratch, prepares it with the Xilinx 2022.2 cross-compiler, and builds against it, so
# vermagic and Module.symvers match the board. Nothing on the board is changed.
#
# Environment: BOARD (ssh host, default ultra96), SOC_BUILD (default /misc/scratch/$USER/soc-design).
# Output: $SOC_BUILD/board_app/fpga_drv.ko. Build example on the board with gcc (see BRINGUP.md).
set -euo pipefail
board=${BOARD:-ultra96}
build=${SOC_BUILD:-/misc/scratch/$USER/soc-design}
demo=${1:-$build/Board_demo}
xgnu=/usr/local/packages/Xilinx_2022.2/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux/bin

[ -f "$demo/board_app/fpga_drv.c" ] || {
    echo "no $demo/board_app/fpga_drv.c: git clone https://github.com/gerstl/Board_demo.git $demo"
    exit 2
}
release=$(ssh -o BatchMode=yes "$board" uname -r)
kdir=$build/kbuild-$release
if [ ! -f "$kdir/scripts/mod/modpost" ]; then
    echo "copying the $release header tree from $board to $kdir"
    rm -rf "$kdir"
    mkdir -p "$kdir"
    ssh -o BatchMode=yes "$board" "tar -C /lib/modules/$release/build -cf - ." | tar -C "$kdir" -xf -
    # Host tools need a newer gcc than the system one (Lab 1 handout section 2).
    bash -lc "module load gcc/14 >/dev/null 2>&1; make -C '$kdir' ARCH=arm64 CROSS_COMPILE=$xgnu/aarch64-linux-gnu- modules_prepare"
fi
[ "$(cat "$kdir/include/config/kernel.release")" = "$release" ] || { echo "prepared tree is not $release"; exit 1; }

out=$build/board_app
rm -rf "$out"
cp -r "$demo/board_app" "$out"
# The Board_demo Makefile passes M=$(PWD), so make must run from inside the directory.
(cd "$out" && PATH=$xgnu:$PATH make KDIR="$kdir" KFLAGS="-DDEBUG -fno-stack-protector" fpga_drv.ko)
vermagic=$("$xgnu/aarch64-linux-gnu-objcopy" -O binary --only-section=.modinfo "$out/fpga_drv.ko" /dev/stdout |
           tr '\0' '\n' | sed -n 's/^vermagic=//p')
echo "built $out/fpga_drv.ko, vermagic: $vermagic"
sha256sum "$out/fpga_drv.ko"
