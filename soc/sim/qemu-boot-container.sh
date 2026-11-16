#!/usr/bin/env bash
set -euo pipefail

boot_script=${QEMU_BOOT_SCRIPT:-/home/xilinx/qemu-boot}
wrapper_path=/home/xilinx/qemu-bin

[[ -r "$boot_script" ]] || { printf 'qemu-boot not found: %s\n' "$boot_script" >&2; exit 1; }
grep -q '^QEMU_PATH=' "$boot_script" || { printf 'QEMU_PATH assignment missing in %s\n' "$boot_script" >&2; exit 1; }

# Watch console output; each time it ends with the next expected prompt, send its reply.
# Pairs are "prompt|reply" in order: login, then password.
# Remaining terminal input is forwarded to QEMU through a FIFO.
fifo=$(mktemp -u); mkfifo "$fifo"
exec 3<>"$fifo" 4<&0
cat <&4 >&3 & fwd=$!
trap 'kill $fwd 2>/dev/null; rm -f "$fifo"' EXIT

bash <(sed "s|^QEMU_PATH=.*|QEMU_PATH=$wrapper_path|" "$boot_script") "$@" <&3 |
{
    steps=("xilinx-zcu102-20222 login: |petalinux" "Password: |petalinux")
    buf= n=0
    while IFS= read -r -N1 c; do
        printf '%s' "$c"
        (( n >= ${#steps[@]} )) && continue
        buf+=$c; (( ${#buf} > 200 )) && buf=${buf: -200}
        if [[ $buf == *"${steps[n]%|*}" ]]; then
            echo "${steps[n]##*|}" >&3; n=$((n+1)); buf=
        fi
    done
}
