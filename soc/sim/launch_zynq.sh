#!/usr/bin/env bash
# Launch the selected host SystemC platform using paths relative to Lab3.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./launch_zynq.sh -dma|-pio

  -dma    Launch part3/dot_product_dma/bin/zynqmp_dma
  -pio    Launch part3/dot_product/bin/zynqmp
  -h      Show this help

Connects to unix:./tmp/qemu-rport-_amba@0_cosim@0 with a 1000000 ns quantum.
Start QEMU in another terminal from Lab3: ./qemu-boot --cosim 1000000
Build first: make -C part3/dot_product_dma platform  (DMA)
         or make -C part3/dot_product platform      (PIO)
EOF
}

if (($# != 1)); then
    usage >&2
    exit 2
fi

case "$1" in
    -dma|dma) model=part3/dot_product_dma; binary=zynqmp_dma ;;
    -pio|pio) model=part3/dot_product; binary=zynqmp ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
lab_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$lab_dir"
executable=./$model/bin/$binary
if [[ ! -x "$executable" ]]; then
    printf 'launch_zynq: missing executable %s; build with: make -C %s platform\n' \
        "$executable" "$model" >&2
    exit 1
fi

exec "$executable" unix:./tmp/qemu-rport-_amba@0_cosim@0 1000000
