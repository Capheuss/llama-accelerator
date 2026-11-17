#!/bin/bash
# Run soc/vivado/build.tcl in batch mode, in the background, with a log (#7).
#
#   SOC_IP_REPO=<hls ip dir> soc/vivado/build.sh [--fg]
#   SOC_HLS_TCL=<run_hls.tcl> SOC_IP_REPO=<the ip dir it exports> soc/vivado/build.sh [--fg]
#
# With SOC_HLS_TCL, Vitis HLS runs that script first (into the same log), so one command builds
# from a clean clone to a bitstream.
# Takes the same SOC_* variables as build.tcl (see its header). The log is
# logs/vivado-<SOC_NAME>-<time>.log; follow it with tail -f. --fg waits and returns
# Vivado's exit status. Vivado runs inside SOC_BUILD, so its .Xil/, journal and
# pid files land in your scratch directory, not in the repository.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
: "${USER:=$(id -un)}"
scratch=/misc/scratch/$USER
build=$(realpath -m "${SOC_BUILD:-$scratch/soc-design/build}")
name=${SOC_NAME:-llama_accel}
case "$build/" in
    "$scratch"/*) ;;
    *) echo "build.sh: SOC_BUILD=$build is not under $scratch" >&2; exit 2 ;;
esac
case "$build/" in
    "$repo"/*) echo "build.sh: SOC_BUILD=$build is inside the repository" >&2; exit 2 ;;
esac
[ -n "${SOC_IP_REPO:-}" ] || { echo "build.sh: set SOC_IP_REPO to the exported HLS IP directory" >&2; exit 2; }
# Vivado runs inside SOC_BUILD, so a relative path would resolve there: make each one absolute
# against the caller's directory first (#78: SOC_OVERLAY=soc/overlay landed in SOC_BUILD/soc/overlay).
SOC_IP_REPO=$(realpath -m "$SOC_IP_REPO")
[ -z "${SOC_OVERLAY:-}" ] || SOC_OVERLAY=$(realpath -m "$SOC_OVERLAY")
[ -z "${SOC_LOGS:-}" ] || SOC_LOGS=$(realpath -m "$SOC_LOGS")
if [ -n "${SOC_HLS_TCL:-}" ]; then
    SOC_HLS_TCL=$(realpath "$SOC_HLS_TCL")
    [ -f "$SOC_HLS_TCL" ] || { echo "build.sh: no HLS script $SOC_HLS_TCL" >&2; exit 2; }
elif [ ! -f "$SOC_IP_REPO/component.xml" ]; then
    echo "build.sh: no component.xml in $SOC_IP_REPO; export the IP or set SOC_HLS_TCL" >&2; exit 2
fi

mkdir -p "$build" "$repo/logs"
log=$repo/logs/vivado-$name-$(date +%Y%m%d-%H%M%S).log
export SOC_BUILD=$build SOC_NAME=$name SOC_IP_REPO
[ -z "${SOC_OVERLAY:-}" ] || export SOC_OVERLAY
[ -z "${SOC_LOGS:-}" ] || export SOC_LOGS
xilinx=/usr/local/packages/Xilinx_2022.2

run() {
    cd "$build"
    if [ -n "${SOC_HLS_TCL:-}" ]; then
        # shellcheck disable=SC1091
        source "$xilinx/Vitis_HLS/2022.2/settings64.sh" >/dev/null
        # Remove the previous export, so the check below means this run exported the IP.
        rm -f "$SOC_IP_REPO/component.xml"
        echo "build.sh: vitis_hls -f $SOC_HLS_TCL" >> "$log"
        vitis_hls -f "$SOC_HLS_TCL" >> "$log" 2>&1 || { echo "build.sh: vitis_hls failed; vivado exit 1" >> "$log"; return 1; }
        [ -f "$SOC_IP_REPO/component.xml" ] || { echo "build.sh: HLS exported no IP at $SOC_IP_REPO; vivado exit 1" >> "$log"; return 1; }
    fi
    # shellcheck disable=SC1091
    source "$xilinx/Vivado/2022.2/settings64.sh" >/dev/null
    # Console output appended to the one log (-log would truncate it, losing the HLS part).
    local rc=0
    vivado -mode batch -nojournal -nolog -notrace -source "$repo/soc/vivado/build.tcl" >> "$log" 2>&1 || rc=$?
    echo "build.sh: vivado exit $rc" >> "$log"
    return $rc
}

if [ "${1:-}" = --fg ]; then
    run
else
    ( run ) &
    echo "build.sh: started (pid $!), log $log"
fi
