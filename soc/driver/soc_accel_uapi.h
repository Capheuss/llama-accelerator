/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/*
 * soc_accel user-space interface (#64): shared by the kernel module and its users (the HAL,
 * soc/driver/test_soc_accel.py).
 *
 * One process opens /dev/soc_accel at a time. It may allocate up to SOC_ACCEL_MAX_BUFFERS
 * physically contiguous buffers of at most max_alloc bytes each. Each lives until the file is
 * closed (after every mapping of it is gone); there is no separate free. Many smaller buffers
 * instead of one large one, because CMA fragments over a board's uptime (driver allocations that
 * cannot be moved split the region), while GEMV rows are independent: a weight matrix can be split
 * by rows across buffers, one job per piece (PLAN.md section 5.4).
 *
 * mmap offsets:
 *   alloc.mmap_offset    a buffer (offsets within it are allowed), mapped non-cacheable, or
 *                        cacheable (write-back) if allocated with SOC_ACCEL_ALLOC_CACHEABLE. A
 *                        cacheable buffer is the user's to keep coherent with the IP: clean and
 *                        invalidate (DC CIVAC) by address around each job (INTERFACE.md 6.3).
 *   SOC_ACCEL_MMAP_REGS  the accelerator's register window, mapped as device memory
 * Mapping the registers is only safe while a bitstream with the IP is loaded: an unconfigured
 * PL address can hang the AXI bus.
 *
 * The driver reads one register, AP_CTRL, and only to decide when to free buffers: at release, the
 * deferred-free work and remove, and only for a file that successfully mapped the register window
 * (the only way to start a job). It never writes a register. The rule (soc/docs/INTERFACE.md
 * section 7, soc/sw/BRINGUP.md section 4.2):
 *   - closing frees every buffer, unless the IP is still busy ((AP_CTRL & (AP_START | AP_IDLE)) !=
 *     AP_IDLE); then the buffers stay allocated and are freed once it is idle;
 *   - on module or overlay removal, pending buffers get up to 2 s; if the IP is still busy then,
 *     they are left allocated until a reboot rather than freed.
 * A file that never mapped the registers is freed at once and no register is read.
 */
#ifndef SOC_ACCEL_UAPI_H
#define SOC_ACCEL_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define SOC_ACCEL_DEVICE       "/dev/soc_accel"
#define SOC_ACCEL_UAPI_VERSION 3
#define SOC_ACCEL_MAX_BUFFERS  128 /* (128 + 1) * STRIDE stays below SOC_ACCEL_MMAP_REGS */

struct soc_accel_info {
	__u32 version;     /* SOC_ACCEL_UAPI_VERSION */
	__u32 max_buffers; /* SOC_ACCEL_MAX_BUFFERS */
	__u64 reg_base;    /* physical base of the register window (from the device tree) */
	__u64 reg_size;
	__u64 max_alloc;   /* largest single buffer the driver will try to allocate */
};

struct soc_accel_alloc {
	__u64 size;        /* in: bytes wanted; out: bytes allocated (page aligned) */
	__u64 dma_addr;    /* out: bus address, the address the PL masters use */
	__u64 mmap_offset; /* out: pass to mmap() to map this buffer */
	__u32 index;       /* out: 0 for the first buffer of this file, then 1, 2, ... */
	__u32 flags;       /* in: SOC_ACCEL_ALLOC_* (unknown bits: EINVAL); out: unchanged */
};

#define SOC_ACCEL_ALLOC_CACHEABLE 1u /* map write-back cacheable instead of non-cacheable (#77) */

#define SOC_ACCEL_IOC_MAGIC 0xA7
#define SOC_ACCEL_IOC_INFO  _IOR(SOC_ACCEL_IOC_MAGIC, 1, struct soc_accel_info)
#define SOC_ACCEL_IOC_ALLOC _IOWR(SOC_ACCEL_IOC_MAGIC, 2, struct soc_accel_alloc)

/* Buffer i is mapped at offset (i + 1) * SOC_ACCEL_MMAP_STRIDE; the registers sit above them all. */
#define SOC_ACCEL_MMAP_STRIDE (1ULL << 32)
#define SOC_ACCEL_MMAP_REGS   (1ULL << 40)

#endif /* SOC_ACCEL_UAPI_H */
