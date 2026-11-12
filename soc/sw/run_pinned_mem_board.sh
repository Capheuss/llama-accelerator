#!/bin/sh
# Issue #11 board run: huge-page pinned memory, as root, in four ways. Writes one log.
#
#   sudo ./run_pinned_mem_board.sh [MB]        (default 800 MB = 400 huge pages)
#
# The test binary: $TEST if set, else ./test_pinned_mem next to this script (the copy step
# in BRINGUP.md), else bin/arm/test_pinned_mem (make ARM=1, run in place from a checkout).
#
# Changes to the shared board while it runs (announce in the team channel first):
#   - takes up to MB of RAM as huge pages, given back at the end of each run
#   - runs 3 and 4 drop the clean page cache (files are re-read from SD later) and compact memory
#   - probes /dev/dma_heap/{reserved,system}; buffers are freed at once
# The test raises nr_hugepages / nr_overcommit_hugepages by what it needs and takes exactly that
# off again when it frees, also on Ctrl-C or kill. This script writes no sysctl itself, so it
# cannot undo another process's change; it only reports the values before and after.
set -u
cd "$(dirname "$0")"
MB=${1:-800}
if [ -z "${TEST:-}" ]; then
    TEST=./test_pinned_mem
    [ -x "$TEST" ] || TEST=./bin/arm/test_pinned_mem
fi
if [ ! -x "$TEST" ]; then
    echo "no test binary: build with 'make ARM=1' (bin/arm/) or copy test_pinned_mem next to $0, or set TEST="
    exit 2
fi
if [ "$(id -u)" -ne 0 ]; then
    echo "run as root: sudo $0 [MB]"
    exit 2
fi
mkdir -p logs
LOG=logs/pinned-$(date +%Y%m%d-%H%M%S).log
NR0=$(cat /proc/sys/vm/nr_hugepages)
OVER0=$(cat /proc/sys/vm/nr_overcommit_hugepages)

# CMA region as BASE:MB. The boot-time "cma: Reserved" line leaves the dmesg ring buffer after
# a while, so debugfs comes first. CMA=BASE:MB or CMA=none overrides. Without it, stop: the
# in-CMA chunk count is the point of the long-uptime run.
cma_debugfs() {
    for d in /sys/kernel/debug/cma/*/; do
        [ -r "$d/base_pfn" ] && [ -r "$d/count" ] || continue
        pfn=$(cat "$d/base_pfn")
        cnt=$(cat "$d/count")
        printf '0x%x:%d\n' $((pfn * 4096)) $((cnt * 4096 / 1048576))
        return 0
    done
    return 1
}
if [ -z "${CMA:-}" ]; then
    CMA=$(cma_debugfs) ||
        CMA=$(dmesg | sed -n 's/.*cma: Reserved \([0-9]*\) MiB at \(0x[0-9a-f]*\).*/\2:\1/p' | head -n 1)
fi
if [ -z "$CMA" ]; then
    echo "cannot find the CMA region (no /sys/kernel/debug/cma, no 'cma: Reserved' in dmesg)."
    echo "Set CMA=BASE:MB (e.g. CMA=0x75800000:128) or CMA=none and run again."
    exit 2
fi
CMA_ARG=""
[ "$CMA" != none ] && CMA_ARG="--cma $CMA"

run() {
    echo "=== $* ($(date +%T))"
    "$TEST" "$@"
    echo "exit=$?"
    echo
}

{
    echo "=== board"
    date
    uname -r
    uptime
    echo "cores online: $(nproc)"
    sha256sum "$TEST"
    grep -E 'MemTotal|MemFree|MemAvailable|^Cached|CmaTotal|CmaFree' /proc/meminfo
    echo "buddyinfo:"
    cat /proc/buddyinfo
    echo "largest processes (a busy board limits what can be granted):"
    ps -eo user,rss,etime,comm --sort=-rss | head -n 6
    echo "nr_hugepages=$NR0 nr_overcommit_hugepages=$OVER0 cma=$CMA"
    echo

    # 1. As the board is: no help from us, overcommit (surplus) pages.
    run --mb "$MB" --partial $CMA_ARG
    # 2. Compact first.
    run --mb "$MB" --partial --compact $CMA_ARG
    # 3. Drop the page cache and compact first. Hold 60 s, re-checking addresses every 10 s
    #    (here, not in case 1, because case 1 may get no pages at all).
    run --mb "$MB" --partial --drop-caches --compact $CMA_ARG --hold 60
    # 4. Same, through the persistent pool (nr_hugepages) instead of overcommit.
    run --mb "$MB" --partial --drop-caches --compact --pool $CMA_ARG
    # 5. Fallback sizes from the dma-heaps (no huge pages taken).
    run --mb 2 --no-devmem --dma-heap /dev/dma_heap/reserved $CMA_ARG
    run --mb 2 --no-devmem --dma-heap /dev/dma_heap/system $CMA_ARG

    echo "=== after"
    grep -E 'MemFree|MemAvailable|^Cached|CmaFree|HugePages_Total|HugePages_Surp' /proc/meminfo
    NR1=$(cat /proc/sys/vm/nr_hugepages)
    OVER1=$(cat /proc/sys/vm/nr_overcommit_hugepages)
    echo "nr_hugepages $NR0 -> $NR1, nr_overcommit_hugepages $OVER0 -> $OVER1"
    if [ "$NR1" != "$NR0" ] || [ "$OVER1" != "$OVER0" ]; then
        echo "WARNING: the huge-page sysctls changed. Another process may have changed them, or a"
        echo "test run was killed with SIGKILL before it could free. Check before resetting them."
    fi
    echo "buddyinfo:"
    cat /proc/buddyinfo
} 2>&1 | tee "$LOG"
echo "log: $(pwd)/$LOG"
