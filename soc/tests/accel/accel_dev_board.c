/* Board backend of accel_test (#18): buffers and registers through soc_accel.ko (#64). */
#define _GNU_SOURCE
#include "accel_dev.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "soc_accel_regs.h"
#include "soc_accel_uapi.h"

static int                 fd = -1;
static volatile uint32_t * regs;
static size_t              reg_size;

int accel_dev_open(char * err, size_t errlen) {
    struct soc_accel_info info;
    fd = open(SOC_ACCEL_DEVICE, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        snprintf(err, errlen, "open %s: %s", SOC_ACCEL_DEVICE, strerror(errno));
        return -1;
    }
    if (ioctl(fd, SOC_ACCEL_IOC_INFO, &info) < 0) {
        snprintf(err, errlen, "SOC_ACCEL_IOC_INFO: %s", strerror(errno));
        return -1;
    }
    if (info.version != SOC_ACCEL_UAPI_VERSION) {
        snprintf(err, errlen, "driver interface version %u, this test is built for %u", info.version,
                 SOC_ACCEL_UAPI_VERSION);
        return -1;
    }
    if (info.reg_size < SOC_ACCEL_MAP_SIZE) {
        snprintf(err, errlen, "register window of %llu bytes, need %u", (unsigned long long) info.reg_size,
                 SOC_ACCEL_MAP_SIZE);
        return -1;
    }
    /* Mapping the registers is safe only with a bitstream holding the IP loaded (soc_accel_uapi.h);
     * accel_board_test.sh loads it before this runs. */
    reg_size = (size_t) info.reg_size;
    void * m = mmap(NULL, reg_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) SOC_ACCEL_MMAP_REGS);
    if (m == MAP_FAILED) {
        snprintf(err, errlen, "mmap of the registers: %s", strerror(errno));
        return -1;
    }
    regs = (volatile uint32_t *) m;
    printf("device: %s, registers at 0x%llx (%llu bytes), largest buffer %llu MB\n", SOC_ACCEL_DEVICE,
           (unsigned long long) info.reg_base, (unsigned long long) info.reg_size,
           (unsigned long long) (info.max_alloc >> 20));
    return 0;
}

int accel_dev_alloc(size_t size, accel_buf * b, int cacheable) {
    struct soc_accel_alloc a;
    memset(&a, 0, sizeof(a));
    a.size  = size;
    a.flags = cacheable ? SOC_ACCEL_ALLOC_CACHEABLE : 0;
    if (ioctl(fd, SOC_ACCEL_IOC_ALLOC, &a) < 0) {
        return -1;
    }
    /* Every job address is 32 bits and must end below the DDR top (INTERFACE.md section 7). */
    if (a.dma_addr + a.size > SOC_ACCEL_DDR_TOP) {
        fprintf(stderr, "buffer at 0x%llx is above the 2 GB the IP reaches\n", (unsigned long long) a.dma_addr);
        return -1;
    }
    void * m = mmap(NULL, (size_t) a.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) a.mmap_offset);
    if (m == MAP_FAILED) {
        return -1;
    }
    b->cpu  = (uint8_t *) m;
    b->bus  = (uint32_t) a.dma_addr;
    b->size = (size_t) a.size;
    return 0;
}

uint32_t accel_rd(uint32_t off) {
    return regs[off / 4];
}

void accel_wr(uint32_t off, uint32_t v) {
    regs[off / 4] = v;
}

void accel_mb(void) {
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

const char * accel_dev_name(void) {
    return "board (/dev/soc_accel)";
}
