#!/bin/sh
# Issue #11 board run: huge-page pinned memory, as root, in four ways. Writes one log.
#
#   sudo ./run_pinned_mem_board.sh [MB]        (default 800 MB = 400 huge pages)
#
# Changes to the shared board while it runs (announce in the team channel first):
#   - takes up to MB of RAM as huge pages, given back at the end of each run
#   - runs 3 and 4 drop the clean page cache (files are re-read from SD later) and compact memory
#   - probes /dev/dma_heap/{reserved,system}; buffers are freed at once
# nr_hugepages and nr_overcommit_hugepages are put back to their starting values on exit.
set -u
cd "$(dirname "$0")"
MB=${1:-800}
TEST=./test_pinned_mem
if [ "$(id -u)" -ne 0 ]; then
    echo "run as root: sudo $0 [MB]"
    exit 2
fi
mkdir -p logs
LOG=logs/pinned-$(date +%Y%m%d-%H%M%S).log
NR0=$(cat /proc/sys/vm/nr_hugepages)
OVER0=$(cat /proc/sys/vm/nr_overcommit_hugepages)
restore() {
    echo "$NR0" > /proc/sys/vm/nr_hugepages
    echo "$OVER0" > /proc/sys/vm/nr_overcommit_hugepages
}
trap restore EXIT INT TERM

# CMA region, e.g. "cma: Reserved 128 MiB at 0x0000000075800000"
CMA=$(dmesg | sed -n 's/.*cma: Reserved \([0-9]*\) MiB at \(0x[0-9a-f]*\).*/\2:\1/p' | head -n 1)
CMA_ARG=""
[ -n "$CMA" ] && CMA_ARG="--cma $CMA"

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
    echo "buddyinfo:"
    cat /proc/buddyinfo
} 2>&1 | tee "$LOG"
echo "log: $(pwd)/$LOG"
