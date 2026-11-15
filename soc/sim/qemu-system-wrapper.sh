#!/usr/bin/env bash
set -euo pipefail

qemu_sysroot=${QEMU_SYSROOT:-/misc/linuxws/packages/Xilinx_2022.2/petalinux/2022.2/components/yocto/buildtools/sysroots/x86_64-petalinux-linux}
qemu_binary=$qemu_sysroot/usr/bin/$(basename -- "$0")

[[ -x "$qemu_binary" ]] || { printf 'QEMU binary not found: %s\n' "$qemu_binary" >&2; exit 1; }
export LD_LIBRARY_PATH="$qemu_sysroot/lib:$qemu_sysroot/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$qemu_binary" "$@"
