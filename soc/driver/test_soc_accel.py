#!/usr/bin/env python3
"""#64: user-space test of soc_accel.ko on the board (root, module loaded and overlay applied).

    sudo python3 test_soc_accel.py [--mb 700] [--regs]

1. INFO: the register window is the one the overlay gives (0xA0000000, 64 KiB).
2. ALLOC: one buffer of --mb MiB; its bus address and end lie inside the PL masters' 2 GB window.
   A second ALLOC on the same file is refused (EEXIST), and a second open is refused (EBUSY).
3. Copy time: fill the whole buffer through its mapping from a cached 1 MiB source, as the HAL's
   one-time weight copy will (the mapping is non-cacheable).
4. Address proof: write an offset-unique pattern at sample offsets (start, every 64 MiB, end)
   through the mapping, and read each back through /dev/mem at the reported bus address.
5. --regs, only with a bitstream holding the IP loaded (an unconfigured PL address can hang the
   bus): map the register window, write and read back hls_macc's argument register A (0x10).
6. Close, and CmaFree comes back.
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
ALLOC_FMT = "QQ"      # struct soc_accel_alloc
MMAP_REGS = 1 << 40
PL_WINDOW = 2 << 30
REG_BASE, REG_SIZE = 0xA0000000, 0x10000
MIB = 1 << 20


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mb", type=int, default=700, help="buffer size in MiB (default 700)")
    ap.add_argument("--regs", action="store_true", help="also test the register window (bitstream loaded)")
    args = ap.parse_args()
    size = args.mb * MIB

    cma0 = cma_free_kb()
    out(f"test_soc_accel: {args.mb} MiB, CmaFree before {cma0} kB")
    fd = os.open(DEVICE, os.O_RDWR | os.O_CLOEXEC)

    info = bytearray(struct.calcsize(INFO_FMT))
    fcntl.ioctl(fd, IOC_INFO, info, True)
    version, _, reg_base, reg_size, max_alloc = struct.unpack(INFO_FMT, info)
    check(version == 1 and reg_base == REG_BASE and reg_size == REG_SIZE,
          f"INFO: version {version}, registers {reg_base:#x} size {reg_size:#x}, max_alloc {max_alloc >> 20} MiB")

    try:
        os.open(DEVICE, os.O_RDWR | os.O_CLOEXEC)
        check(False, "a second open is refused")
    except OSError as e:
        check(e.errno == errno.EBUSY, f"a second open is refused ({e.strerror})")

    req = bytearray(struct.pack(ALLOC_FMT, size, 0))
    t0 = time.time()
    fcntl.ioctl(fd, IOC_ALLOC, req, True)
    got, dma = struct.unpack(ALLOC_FMT, req)
    check(got >= size and dma % mmap.PAGESIZE == 0 and dma + got <= PL_WINDOW,
          f"ALLOC: {got >> 20} MiB at {dma:#x} to {dma + got:#x} in {time.time() - t0:.2f} s, "
          f"inside the 2 GB PL window; CmaFree now {cma_free_kb()} kB")
    try:
        fcntl.ioctl(fd, IOC_ALLOC, bytearray(struct.pack(ALLOC_FMT, MIB, 0)), True)
        check(False, "a second ALLOC is refused")
    except OSError as e:
        check(e.errno == errno.EEXIST, f"a second ALLOC is refused ({e.strerror})")

    buf = mmap.mmap(fd, got, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=0)

    src = bytes(range(256)) * (MIB // 256)
    t0 = time.time()
    for off in range(0, got, MIB):
        buf[off:off + MIB] = src
    dt = time.time() - t0
    check(buf[got - MIB:got] == src, f"copy: {got >> 20} MiB in {dt:.2f} s, {got / MIB / dt:.0f} MiB/s into the uncached buffer")

    step = 64 * MIB
    samples = sorted(set(list(range(0, got, step)) + [got - 64 * 1024]))
    chunk = 64 * 1024
    for off in samples:
        buf[off:off + chunk] = pattern(off, chunk)
    mem = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)
    bad = []
    for off in samples:
        page = (dma + off) & ~(mmap.PAGESIZE - 1)
        delta = dma + off - page
        with mmap.mmap(mem, delta + chunk, mmap.MAP_SHARED, mmap.PROT_READ, offset=page) as m:
            if m[delta:delta + chunk] != pattern(off, chunk):
                bad.append(off)
    os.close(mem)
    check(not bad, f"address proof: {len(samples)} samples of 64 KiB read back through /dev/mem at {dma:#x}+offset"
          + (f"; mismatches at {[hex(b) for b in bad]}" if bad else ""))

    if args.regs:
        regs = mmap.mmap(fd, REG_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=MMAP_REGS)
        ctrl = struct.unpack_from("<I", regs, 0x00)[0]
        struct.pack_into("<I", regs, 0x10, 0x1234_5678)
        back = struct.unpack_from("<I", regs, 0x10)[0]
        check(back == 0x1234_5678, f"registers: AP_CTRL {ctrl:#x}; wrote 0x12345678 to A (0x10), read back {back:#x}")
        regs.close()

    buf.close()
    os.close(fd)
    time.sleep(0.5)
    cma1 = cma_free_kb()
    check(cma1 >= cma0 - 16 * 1024, f"close: CmaFree {cma1} kB (before {cma0} kB)")

    out(f"test_soc_accel: {'PASS' if not failures else f'FAIL ({len(failures)})'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
