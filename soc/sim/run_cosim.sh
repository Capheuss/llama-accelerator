#!/usr/bin/env bash
set -euo pipefail

repo_root=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
user_name=${USER:-$(id -un)}
course_images=${COURSE_IMAGES:-/home/projects/gerstl/ece382m/images/linux}
qemu_boot=${QEMU_BOOT:-/home/projects/gerstl/ece382m/qemu-boot}
qemu_sysroot=${QEMU_SYSROOT:-/misc/linuxws/packages/Xilinx_2022.2/petalinux/2022.2/components/yocto/buildtools/sysroots/x86_64-petalinux-linux}
sim_work=${SIM_WORK:-/misc/scratch/$user_name/soc-sim/podman-cosim}
llama_cli=${LLAMA_CLI:-/misc/scratch/$user_name/llama-accelerator/build/bin/llama-cli}
driver=${DMA_DRIVER:-$repo_root/soc/sim/part3/dot_product_dma/driver/dp_accel_dma.ko}
quantum=${SYNC_QUANTUM:-1000000}
image=${COSIM_IMAGE:-llama-soc-cosim:2020.2-course-qemu}
container_name=${COSIM_CONTAINER:-llama-cosim-$user_name}
podman_root=${PODMAN_ROOT:-/var/tmp/podman-$user_name/overlay-storage}
podman_runroot=${PODMAN_RUNROOT:-/var/tmp/podman-$user_name/overlay-run}
http_port=${SIM_HTTP_PORT:-$((18000 + $(id -u) % 10000))}
model_url=https://huggingface.co/afrideva/Tinystories-gpt-0.1-3m-GGUF/resolve/3cad9ac61b9fa06f2647b6b77d38640bfa1766aa/tinystories-gpt-0.1-3m.Q8_0.gguf
model_sha256=146003d05fdde06675dc2ee6102c067c356a12de7402b85f10f10bdbb2c6d353
socket_path=$sim_work/tmp/qemu-rport-_amba@0_cosim@0

podman_cmd=(podman --root "$podman_root" --runroot "$podman_runroot" \
    --storage-driver overlay --storage-opt ignore_chown_errors=true)

usage() {
    cat <<EOF
Usage: $(basename "$0") [start|systemc|stop]

Environment overrides:
  COURSE_IMAGES  Course QEMU images (default: /home/projects/gerstl/ece382m/images/linux)
  LLAMA_CLI      ARM llama-cli (default: /misc/scratch/$user_name/llama-arm/bin/llama-cli)
  DMA_DRIVER     Guest driver (default: repository driver)
  SIM_WORK       Scratch run directory (default: /misc/scratch/$user_name/soc-sim/podman-cosim)
  SIM_HTTP_PORT  Loopback artifact-server port (default: $http_port)
  QEMU_BOOT      Course qemu-boot script
    QEMU_SYSROOT   Course QEMU 2022.2 sysroot (default: /misc/linuxws/.../x86_64-petalinux-linux)

Run "start" in terminal 1. In terminal 2, run "systemc". In the guest, download
the staged files from http://10.0.2.2:$http_port, load the driver, and run
hal_transcript_test.sh. Use "stop" to remove the Podman container afterwards.
EOF
}

die() {
    printf 'run_cosim: %s\n' "$1" >&2
    exit 1
}

prepare() {
    [[ $(uname -m) == x86_64 ]] || die "run on an x86_64 host"
    [[ $http_port =~ ^[0-9]+$ && $http_port -ge 1 && $http_port -le 65535 ]] || \
        die "SIM_HTTP_PORT must be an integer from 1 to 65535"
    command -v podman >/dev/null || die "podman is required"
    [[ -x "$qemu_boot" ]] || die "qemu-boot is not executable: $qemu_boot"
    [[ -x "$qemu_sysroot/lib/ld-linux-x86-64.so.2" ]] || die "QEMU sysroot loader not found: $qemu_sysroot"
    [[ -x "$qemu_sysroot/usr/bin/qemu-system-aarch64" ]] || die "course QEMU binary not found in $qemu_sysroot"
    [[ -d "$course_images" ]] || die "course image directory not found: $course_images"
    [[ -f "$course_images/petalinux-sdimage.wic" ]] || die "missing petalinux-sdimage.wic"
    [[ -f "$course_images/zynqmp-qemu-multiarch-pmu.dtb" ]] || die "missing QEMU PMU device tree"
    [[ -f "$course_images/zynqmp-qemu-multiarch-arm.cosim.dtb" ]] || die "missing QEMU co-sim device tree"
    [[ -x "$llama_cli" ]] || die "ARM llama-cli not found: $llama_cli"
    [[ -f "$driver" ]] || die "DMA driver not found: $driver"

    mkdir -p "$sim_work/images/linux" "$sim_work/tmp" "$sim_work/stage"
    if [[ ! -f "$sim_work/images/linux/petalinux-sdimage.wic" ]]; then
        cp --reflink=auto "$course_images/petalinux-sdimage.wic" \
            "$sim_work/images/linux/petalinux-sdimage.wic"
    fi
    [[ -w "$sim_work/images/linux/petalinux-sdimage.wic" ]] || \
        die "scratch WIC is not writable: $sim_work/images/linux/petalinux-sdimage.wic"
    for source in "$course_images"/*; do
        name=$(basename "$source")
        [[ $name == petalinux-sdimage.wic ]] || \
            ln -sfn "/course-images/$name" "$sim_work/images/linux/$name"
    done

    install -m 0755 "$llama_cli" "$sim_work/stage/llama-cli"
    install -m 0644 "$driver" "$sim_work/stage/dp_accel_dma.ko"
    install -m 0755 "$repo_root/soc/tests/hal_transcript_test.sh" \
        "$sim_work/stage/hal_transcript_test.sh"

    if ! "${podman_cmd[@]}" image inspect "$image" >/dev/null 2>&1; then
        "${podman_cmd[@]}" build --no-cache -f "$repo_root/soc/sim/Dockerfile" -t "$image" \
            "$repo_root/soc/sim"
    fi

    if "${podman_cmd[@]}" container exists "$container_name"; then
        running=$("${podman_cmd[@]}" inspect --format '{{.State.Running}}' "$container_name")
        [[ $running != true ]] || die "container '$container_name' is already running; use systemc or stop"
        "${podman_cmd[@]}" rm -f "$container_name" >/dev/null
    fi
    find "$sim_work/tmp" -mindepth 1 -maxdepth 1 -name 'qemu-*' -delete
    "${podman_cmd[@]}" run -d --name "$container_name" --network host \
        --security-opt label=disable \
        -v "$sim_work/tmp:/home/xilinx/tmp" \
        -v "$sim_work/stage:/home/xilinx/stage" \
        -v "$sim_work/images/linux:/home/xilinx/images/linux" \
        -v "$course_images:/course-images:ro" \
        -v "$qemu_boot:/home/xilinx/qemu-boot:ro" \
        -v "$repo_root/soc/sim/qemu-boot-container.sh:/home/xilinx/qemu-boot-container.sh:ro" \
        -v "$qemu_sysroot:$qemu_sysroot:ro" \
        "$image" sleep infinity >/dev/null

    printf 'Downloading TinyStories inside %s...\n' "$container_name"
    "${podman_cmd[@]}" exec "$container_name" wget -q --show-progress \
        -O /home/xilinx/stage/model.gguf "$model_url"
    "${podman_cmd[@]}" exec "$container_name" sh -c \
        'printf "%s  %s\n" "$1" /home/xilinx/stage/model.gguf | sha256sum -c -' \
        sh "$model_sha256"
    "${podman_cmd[@]}" exec -d "$container_name" sh -lc \
        "cd /home/xilinx/stage && exec python3 -m http.server $http_port --bind 127.0.0.1 >/tmp/cosim-http.log 2>&1"
}

start() {
    prepare
    printf 'QEMU workdir: %s\n' "$sim_work"
    printf 'Guest artifact URL: http://10.0.2.2:%s\n' "$http_port"
    printf 'In terminal 2, start SystemC with: %s systemc\n' "$0"
    # exec "${podman_cmd[@]}" exec -it --env "QEMU_SYSROOT=$qemu_sysroot" \
    #     "$container_name" bash /home/xilinx/qemu-boot-container.sh --cosim "$quantum"

}

run_systemc() {
    "${podman_cmd[@]}" container exists "$container_name" || \
        die "container is not prepared; run '$0 start' in terminal 1 first"
    [[ -S "$socket_path" ]] || die "QEMU socket not found; start QEMU in terminal 1 first"
    exec "${podman_cmd[@]}" exec -it "$container_name" \
        /home/xilinx/soc-sim/out/zynqmp_dma \
        "unix:./tmp/qemu-rport-_amba@0_cosim@0" "$quantum"
}

stop() {
    if "${podman_cmd[@]}" container exists "$container_name"; then
        "${podman_cmd[@]}" rm -f "$container_name"
    fi
    printf 'Stop QEMU in terminal 1 with Ctrl-A X if it is still running.\n'
}

action=${1:-start}
case "$action" in
    start) start ;;
    systemc) run_systemc ;;
    stop) stop ;;
    -h|--help|help) usage ;;
    *) usage >&2; exit 2 ;;
esac
