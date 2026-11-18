#!/usr/bin/env python3
"""#64: user-space test of soc_accel.ko on the board (root, module loaded and overlay applied).

    sudo python3 test_soc_accel.py [--mb 700] [--regs]

1. INFO: the register window is the one the overlay gives (0xA0000000, 64 KiB); a second open is
   refused (EBUSY); a buffer above max_alloc is refused (EINVAL).
2. ALLOC: --mb MiB in total, placed the way the HAL will: ask for --chunk MiB buffers and halve the
   size whenever one fails, down to 4 MiB, until the total is reached. The memory is not one
   contiguous block: CMA fragments over a board's uptime, and the HAL splits matrices by rows across
   buffers (PLAN.md section 5.4). Every buffer lies inside the PL masters' 2 GB window.
3. Copy time: fill every buffer through its mapping from a cached 1 MiB source, as the HAL's
   one-time weight copy will (the mappings are non-cacheable).
4. Address proof: write an offset-unique pattern at the start, middle and end of every buffer
   through its mapping, and read each back through /dev/mem at the buffer's bus address.
5. --regs, only with a bitstream holding the IP loaded (an unconfigured PL address can hang the
   bus): map the register window, write and read back hls_macc's argument register A (0x10).
6. Cacheable (#77), run right after step 1 while CMA and the buffer slots are free: a 4 MiB
   SOC_ACCEL_ALLOC_CACHEABLE buffer. A pattern written at its physical address through a cacheable
   /dev/mem mapping reads back through its own mapping, whole and mapped at a page offset; reading
   it is several times faster than reading a 4 MiB non-cacheable buffer (so the mapping really is
   cached); a mapping past its end and an unknown ALLOC flag are refused.
7. Close, and CmaFree comes back.
Prints PASS or FAIL per step; exit 0 only if every step passed.
"""
import argparse
import errno
import fcntl
import mmap
import os
import struct
import sys
import time

DEVICE = "/dev/soc_accel"
MAGIC = 0xA7
INFO_FMT = "IIQQQ"    # struct soc_accel_info
ALLOC_FMT = "QQQII"   # struct soc_accel_alloc
MMAP_REGS = 1 << 40
PL_WINDOW = 2 << 30
REG_BASE, REG_SIZE = 0xA0000000, 0x10000
MIB = 1 << 20
ALLOC_CACHEABLE = 1


def ioc(direction: int, nr: int, fmt: str) -> int:
    return (direction << 30) | (struct.calcsize(fmt) << 16) | (MAGIC << 8) | nr


IOC_INFO = ioc(2, 1, INFO_FMT)      # _IOR
IOC_ALLOC = ioc(3, 2, ALLOC_FMT)    # _IOWR

failures: list[str] = []


def out(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def check(ok: bool, what: str) -> bool:
    out(f"{'PASS' if ok else 'FAIL'}  {what}")
    if not ok:
        failures.append(what)
    return ok


def cma_free_kb() -> int:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("CmaFree:"):
                return int(line.split()[1])
    return -1


def pattern(offset: int, length: int) -> bytes:
    """8-byte words holding their own byte offset in the buffer, xor a constant: unique per word."""
    words = ((offset + i * 8) ^ 0x5A5A_0000_0000_0000 for i in range(length // 8))
    return struct.pack(f"<{length // 8}Q", *words)


def alloc(fd: int, size: int, flags: int = 0) -> tuple[int, int, int] | None:
    """One ALLOC: (size, bus address, mmap offset), or None if no contiguous block of that size."""
    req = bytearray(struct.pack(ALLOC_FMT, size, 0, 0, 0, flags))
    try:
        fcntl.ioctl(fd, IOC_ALLOC, req, True)
    except OSError as e:
        if e.errno == errno.ENOMEM:
            return None
        raise
    got, dma, off, _, _ = struct.unpack(ALLOC_FMT, req)
    return got, dma, off


def read_mibs(m: mmap.mmap, size: int) -> float:
    """MiB/s reading size bytes of m (best of 3)."""
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        m[0:size]
        best = min(best, time.perf_counter() - t0)
    return size / MIB / best


CACHEABLE_SLOTS = 2   # buffers cacheable() keeps until close


def cacheable(fd: int) -> None:
    """Step 6. Runs before the ALLOC step, so CMA and the buffer slots are still free."""
    try:
        alloc(fd, 4 * MIB, 2)
        check(False, "cacheable: an unknown ALLOC flag is refused")
    except OSError as e:
        check(e.errno == errno.EINVAL, f"cacheable: an unknown ALLOC flag is refused ({e.strerror})")
    b, u = alloc(fd, 4 * MIB, ALLOC_CACHEABLE), alloc(fd, 4 * MIB)
    check(b is not None and u is not None, "cacheable: ALLOC of 4 MiB cacheable and 4 MiB non-cacheable")
    if b is None or u is None:
        return
    size, dma, off = b
    page = mmap.PAGESIZE
    # /dev/mem without O_SYNC maps RAM write-back cacheable too (arm64 phys_mem_access_prot). Two
    # cacheable aliases of one physical address meet in the physically indexed data cache, so the
    # pattern reads back through the buffer's mapping with no cache maintenance, only if the mapping
    # really is at dma. (An O_SYNC alias would need DC CIVAC, which Python cannot issue.)
    cmem = os.open("/dev/mem", os.O_RDWR)
    try:
        with mmap.mmap(cmem, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=dma) as pm, \
             mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off) as m, \
             mmap.mmap(fd, page, mmap.MAP_SHARED, mmap.PROT_READ, offset=off + size - page) as tail, \
             mmap.mmap(fd, u[0], mmap.MAP_SHARED, mmap.PROT_READ, offset=u[2]) as unc:
            pm[0:size] = pattern(dma, size)
            check(m[0:size] == pattern(dma, size) and tail[0:page] == pattern(dma + size - page, page),
                  f"cacheable: buffer at {dma:#x} reads back the /dev/mem pattern, whole and at a page offset")
            fast, slow = read_mibs(m, size), read_mibs(unc, size)
            check(fast > 3 * slow, f"cacheable: reads at {fast:.0f} MiB/s, non-cacheable at {slow:.0f} MiB/s")
    finally:
        os.close(cmem)
    try:
        mmap.mmap(fd, size + page, mmap.MAP_SHARED, mmap.PROT_READ, offset=off).close()
        check(False, "cacheable: a mapping past the buffer's end is refused")
    except OSError as e:
        check(True, f"cacheable: a mapping past the buffer's end is refused ({e.strerror})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mb", type=int, default=700, help="total MiB to place (default 700)")
    ap.add_argument("--chunk", type=int, default=128, help="first buffer size to try, MiB (default 128)")
    ap.add_argument("--regs", action="store_true", help="also test the register window (bitstream loaded)")
    args = ap.parse_args()
    total = args.mb * MIB

    cma0 = cma_free_kb()
    out(f"test_soc_accel: {args.mb} MiB in buffers of up to {args.chunk} MiB, CmaFree before {cma0} kB")
    fd = os.open(DEVICE, os.O_RDWR | os.O_CLOEXEC)

    info = bytearray(struct.calcsize(INFO_FMT))
    fcntl.ioctl(fd, IOC_INFO, info, True)
    version, max_buffers, reg_base, reg_size, max_alloc = struct.unpack(INFO_FMT, info)
    check(version == 3 and reg_base == REG_BASE and reg_size == REG_SIZE,
          f"INFO: version {version}, registers {reg_base:#x} size {reg_size:#x}, "
          f"up to {max_buffers} buffers of {max_alloc >> 20} MiB")

    try:
        os.open(DEVICE, os.O_RDWR | os.O_CLOEXEC)
        check(False, "a second open is refused")
    except OSError as e:
        check(e.errno == errno.EBUSY, f"a second open is refused ({e.strerror})")
    try:
        alloc(fd, max_alloc + MIB)
        check(False, "a buffer above max_alloc is refused")
    except OSError as e:
        check(e.errno == errno.EINVAL, f"a buffer above max_alloc is refused ({e.strerror})")

    cacheable(fd)

    bufs = []                       # (size, bus address, mmap offset)
    chunk = min(args.chunk * MIB, max_alloc)
    placed = 0
    t0 = time.time()
    while placed < total and chunk >= 4 * MIB and len(bufs) + CACHEABLE_SLOTS < max_buffers:
        b = alloc(fd, min(chunk, total - placed))
        if b is None:
            chunk //= 2
            continue
        bufs.append(b)
        placed += b[0]
    dt = time.time() - t0
    sizes = sorted({b[0] >> 20 for b in bufs}, reverse=True)
    inside = all(b[1] % mmap.PAGESIZE == 0 and b[1] + b[0] <= PL_WINDOW for b in bufs)
    check(placed >= total and inside,
          f"ALLOC: {placed >> 20} MiB in {len(bufs)} buffers (sizes {sizes} MiB) in {dt:.2f} s, "
          f"all inside the 2 GB PL window; CmaFree now {cma_free_kb()} kB")
    for size, dma, off in bufs:
        out(f"      {size >> 20:4d} MiB at {dma:#x}")

    maps = [mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
            for size, _, off in bufs]

    src = bytes(range(256)) * (MIB // 256)
    t0 = time.time()
    for m, (size, _, _) in zip(maps, bufs):
        for o in range(0, size, MIB):
            n = min(MIB, size - o)
            m[o:o + n] = src[:n]
    dt = time.time() - t0
    check(all(m[0:MIB] == src for m in maps),
          f"copy: {placed >> 20} MiB in {dt:.2f} s, {placed / MIB / dt:.0f} MiB/s into the uncached buffers")

    chunk_b = 64 * 1024
    mem = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
    bad, n_samples = [], 0
    for m, (size, dma, _) in zip(maps, bufs):
        for o in sorted({0, (size // 2) & ~(mmap.PAGESIZE - 1), size - chunk_b}):
            m[o:o + chunk_b] = pattern(dma + o, chunk_b)
            page = (dma + o) & ~(mmap.PAGESIZE - 1)
            delta = dma + o - page
            with mmap.mmap(mem, delta + chunk_b, mmap.MAP_SHARED, mmap.PROT_READ, offset=page) as pm:
                if pm[delta:delta + chunk_b] != pattern(dma + o, chunk_b):
                    bad.append(hex(dma + o))
            n_samples += 1
    check(not bad, f"address proof: {n_samples} samples of 64 KiB (start, middle, end of every buffer) "
          f"read back through /dev/mem" + (f"; mismatches at {bad}" if bad else ""))

    os.close(mem)

    if args.regs:
        regs = mmap.mmap(fd, REG_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=MMAP_REGS)
        ctrl = struct.unpack_from("<I", regs, 0x00)[0]
        struct.pack_into("<I", regs, 0x10, 0x1234_5678)
        back = struct.unpack_from("<I", regs, 0x10)[0]
        check(back == 0x1234_5678, f"registers: AP_CTRL {ctrl:#x}; wrote 0x12345678 to A (0x10), read back {back:#x}")
        regs.close()

    for m in maps:
        m.close()
    os.close(fd)
    time.sleep(0.5)
    cma1 = cma_free_kb()
    check(cma1 >= cma0 - 16 * 1024, f"close: CmaFree {cma1} kB (before {cma0} kB)")

    out(f"test_soc_accel: {'PASS' if not failures else f'FAIL ({len(failures)})'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
