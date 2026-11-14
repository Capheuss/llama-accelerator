#!/bin/bash
# #64: cross-build soc_accel.ko and soc_accel.dtbo on LRC for the board's kernel.
#
#   soc/driver/build.sh [--install]
#
# Uses the board's header tree that soc/sw/build_fpga_drv.sh copies and prepares once in
# $SOC_BUILD/kbuild-<release> (run that first if it is missing). The grader runs the same kernel
# (Ultra96-PYNQ v3.0.1, 5.15.19-xilinx-v2022.1; FINAL_PROJECT_CONTEXT.md), so this build is the
# one we submit. Sources are copied to $SOC_BUILD/soc_accel and built there, so no build output
# lands in the repository. --install copies soc_accel.ko and soc_accel.dtbo into soc/driver/ for
# committing; then run scripts/make_submission.py --ko soc/driver/soc_accel.ko --dtbo soc/driver/soc_accel.dtbo.
# Environment: SOC_BUILD (default /misc/scratch/$USER/soc-design), KERNEL_RELEASE (default
# 5.15.19-xilinx-v2022.1). Nothing on the board is touched.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
build=${SOC_BUILD:-/misc/scratch/$USER/soc-design}
release=${KERNEL_RELEASE:-5.15.19-xilinx-v2022.1}
kdir=$build/kbuild-$release
xgnu=/usr/local/packages/Xilinx_2022.2/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux/bin
out=$build/soc_accel

[ -f "$kdir/include/config/kernel.release" ] || { echo "no prepared kernel tree at $kdir: run soc/sw/build_fpga_drv.sh first" >&2; exit 1; }
[ "$(cat "$kdir/include/config/kernel.release")" = "$release" ] || { echo "$kdir is not $release" >&2; exit 1; }
command -v dtc >/dev/null || { echo "dtc not found" >&2; exit 1; }

rm -rf "$out"
mkdir -p "$out"
cp "$src/soc_accel.c" "$src/soc_accel_uapi.h" "$src/Makefile" "$src/soc_accel.dts" "$out/"
# kbuild writes next to the sources, so make runs inside the copy.
(cd "$out" && PATH=$xgnu:$PATH make -C "$kdir" M="$out" ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu- W=1 modules)
dtc -@ -q -I dts -O dtb -o "$out/soc_accel.dtbo" "$out/soc_accel.dts"

vermagic=$("$xgnu/aarch64-linux-gnu-objcopy" -O binary --only-section=.modinfo "$out/soc_accel.ko" /dev/stdout |
    tr '\0' '\n' | sed -n 's/^vermagic=//p')
case "$vermagic" in
    "$release "*) ;;
    *) echo "vermagic '$vermagic' does not match $release" >&2; exit 1 ;;
esac
echo "built $out/soc_accel.ko (vermagic: $vermagic) and $out/soc_accel.dtbo"
sha256sum "$out/soc_accel.ko" "$out/soc_accel.dtbo"
if [ "${1:-}" = --install ]; then
    cp "$out/soc_accel.ko" "$out/soc_accel.dtbo" "$src/"
    echo "installed into $src; now: python3 scripts/make_submission.py --ko soc/driver/soc_accel.ko --dtbo soc/driver/soc_accel.dtbo"
fi
