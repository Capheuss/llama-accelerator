#!/usr/bin/env python3
"""Try one physically contiguous buffer per size from the CMA dma-heap, then free it (root).

Team board check for the driver-allocated weight buffer (PLAN.md section 5.4).

    sudo python3 cma_alloc_test.py [MB ...]          default: 128 512 700

Uses DMA_HEAP_IOCTL_ALLOC on /dev/dma_heap/reserved (the kernel's default CMA area). Each buffer
is released (its fd closed) before the next size is tried, so nothing is left allocated. Exit 0 if
every size allocated. To probe the limit, pass larger sizes (960 MB failed on our board): the last
line reports the largest size that worked.
"""
import fcntl
import os
import struct
import sys
import time

HEAP = "/dev/dma_heap/reserved"
# struct dma_heap_allocation_data { __u64 len; __u32 fd; __u32 fd_flags; __u64 heap_flags; }
FMT = "QIIQ"
DMA_HEAP_IOCTL_ALLOC = (3 << 30) | (struct.calcsize(FMT) << 16) | (ord("H") << 8) | 0


def out(msg: str) -> None:
    sys.stdout.write(msg + "\n")


def cma_free_kb() -> int:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("CmaFree:"):
                return int(line.split()[1])
    return -1


def main() -> int:
    sizes = [int(a) for a in sys.argv[1:]] or [128, 512, 700]
    with open("/proc/meminfo") as fh:
        cma = " / ".join(ln.split()[1] + " kB" for ln in fh if ln.startswith("Cma"))
    out(f"cma_alloc_test: {HEAP}, CmaTotal/CmaFree before: {cma}")
    heap = os.open(HEAP, os.O_RDWR | os.O_CLOEXEC)
    failures = 0
    largest = 0
    for mb in sizes:
        buf = bytearray(struct.pack(FMT, mb << 20, 0, os.O_RDWR | os.O_CLOEXEC, 0))
        t0 = time.time()
        try:
            fcntl.ioctl(heap, DMA_HEAP_IOCTL_ALLOC, buf, True)
        except OSError as e:
            out(f"  {mb:5d} MB: FAILED after {time.time() - t0:.2f} s ({e.strerror})")
            failures += 1
            continue
        dt = time.time() - t0
        fd = struct.unpack(FMT, buf)[1]
        held = cma_free_kb()
        os.close(fd)
        largest = max(largest, mb)
        out(f"  {mb:5d} MB: ok in {dt:.2f} s (CmaFree while held {held} kB, after release {cma_free_kb()} kB)")
    os.close(heap)
    verdict = "PASS" if failures == 0 else f"{failures} of {len(sizes)} sizes did not allocate"
    out(f"cma_alloc_test: {verdict}; largest that allocated: {largest} MB; CmaFree now {cma_free_kb()} kB")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
