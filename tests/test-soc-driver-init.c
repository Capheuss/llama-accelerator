#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#undef NDEBUG
#include <assert.h>

static int fake_open(const char *, int, ...);
static int fake_close(int);
static int fake_ioctl(int, unsigned long, ...);
static void * fake_mmap(void *, size_t, int, int, int, off_t);
static int fake_munmap(void *, size_t);
static int fake_clock(clockid_t, struct timespec *);
static int fake_atexit(void (*callback)(void)) { (void) callback; return 0; }
#define open fake_open
#define close fake_close
#define ioctl fake_ioctl
#define mmap fake_mmap
#define munmap fake_munmap
#define clock_gettime fake_clock
#define atexit fake_atexit
#include "../ggml/src/ggml-cpu/soc-accel/soc_accel_driver.c"
#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef clock_gettime
#undef atexit

enum scenario { OPEN_FAIL, INFO_FAIL, BAD_ABI, SHORT_REGS, REG_MAP_FAIL, BUSY, PROBE_TIMEOUT,
                BAD_VERSION, BAD_CAPS, ALLOC_FAIL, RES_ALLOC_FAIL, BAD_DMA, IO_MAP_FAIL,
                V3_UNKNOWN_DESIGN, V3_NO_ENGINE, V3_ENGINE, SUCCESS };
static bool v3(enum scenario s) { return s >= V3_UNKNOWN_DESIGN && s <= V3_ENGINE; }
static enum scenario scenario;
static uint32_t * mapped_regs;
static unsigned ticks, live_maps, closes;
static uint32_t alloc_flags[2];
static unsigned n_allocs;

static int fake_open(const char * path, int flags, ...) {
    assert(!strcmp(path, SOC_ACCEL_DEVICE));
    assert(flags & O_CLOEXEC);
    if (scenario == OPEN_FAIL) { errno = ENOENT; return -1; }
    return 99;
}
static int fake_close(int value) { assert(value == 99); closes++; return 0; }
static int fake_ioctl(int value, unsigned long command, ...) {
    assert(value == 99);
    va_list args;
    va_start(args, command);
    void * request = va_arg(args, void *);
    va_end(args);
    if (command == SOC_ACCEL_IOC_INFO) {
        if (scenario == INFO_FAIL) { errno = ENOTTY; return -1; }
        struct soc_accel_info info = {
            .version = scenario == BAD_ABI ? 0 : SOC_ACCEL_UAPI_VERSION,
            .max_buffers = SOC_ACCEL_MAX_BUFFERS,
            .reg_base = SOC_ACCEL_BASE_DEFAULT,
            .reg_size = scenario == SHORT_REGS ? 4 : SOC_ACCEL_MAP_SIZE,
            .max_alloc = 256u << 20,
        };
        memcpy(request, &info, sizeof(info));
        return 0;
    }
    assert(command == SOC_ACCEL_IOC_ALLOC);
    if (scenario == ALLOC_FAIL || (scenario == RES_ALLOC_FAIL && n_allocs == 1)) { errno = ENOMEM; return -1; }
    struct soc_accel_alloc * allocation = request;
    if (n_allocs < 2) { alloc_flags[n_allocs] = allocation->flags; }
    n_allocs++;
    allocation->dma_addr = scenario == BAD_DMA ? SOC_ACCEL_DDR_TOP : 0x100000;
    allocation->mmap_offset = SOC_ACCEL_MMAP_STRIDE;
    return 0;
}
static void * fake_mmap(void * address, size_t size, int prot, int flags, int value, off_t offset) {
    (void) address; (void) prot; (void) flags;
    assert(value == 99);
    bool registers = offset == (off_t) SOC_ACCEL_MMAP_REGS;
    if ((registers && scenario == REG_MAP_FAIL) || (!registers && scenario == IO_MAP_FAIL)) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    void * p = calloc(1, size);
    assert(p);
    live_maps++;
    if (registers) {
        mapped_regs = p;
        mapped_regs[SOC_ACCEL_AP_CTRL / 4] = scenario == BUSY ? 0 : SOC_ACCEL_AP_IDLE;
        mapped_regs[SOC_ACCEL_GIE / 4] = mapped_regs[SOC_ACCEL_IER / 4] = UINT32_MAX;
        mapped_regs[SOC_ACCEL_HW_VERSION / 4] = scenario == BAD_VERSION ? 0 : v3(scenario) ? SOC_V3_VERSION : SOC_ACCEL_VERSION;
        mapped_regs[SOC_ACCEL_HW_CAPS / 4] = SOC_ACCEL_MAKE_CAPS(0, SOC_ACCEL_NACC_LOG2,
                scenario == BAD_CAPS ? 0 : SOC_ACCEL_MAX_VECS, SOC_ACCEL_MAX_BLOCKS);
        if (v3(scenario)) {
            // v3 (INTERFACE.md 11.1): bit 1 is ENGINE, bits 7:5 the design; 5 is no design
            mapped_regs[SOC_ACCEL_HW_CAPS / 4] = SOC_V3_MAKE_CAPS(scenario == V3_UNKNOWN_DESIGN ? 5u : SOC_V3_DESIGN_A16Q4, 1, SOC_V3_MAX_BLOCKS) |
                                                 (scenario == V3_ENGINE ? SOC_V3_CAP_ENGINE : 0u);
        }
    }
    return p;
}
static int fake_munmap(void * p, size_t size) {
    (void) size;
    if (p == mapped_regs) { mapped_regs = NULL; }
    assert(live_maps > 0);
    live_maps--;
    free(p);
    return 0;
}
static int fake_clock(clockid_t id, struct timespec * ts) {
    (void) id;
    ts->tv_sec = ticks / 1000;
    ts->tv_nsec = (ticks++ % 1000) * 1000000;
    if (mapped_regs && scenario != BUSY && scenario != PROBE_TIMEOUT && ticks > 1) {
        mapped_regs[SOC_ACCEL_AP_CTRL / 4] = SOC_ACCEL_AP_IDLE;
    }
    return 0;
}
int main(void) {
    unsetenv("SOC_ACCEL_DEVICE");
    unsetenv("SOC_ACCEL_ARENA_MB");
    for (scenario = OPEN_FAIL; scenario <= SUCCESS; scenario++) {
        ticks = closes = n_allocs = 0;
        failed = false;
        int result = soc_accel_dev_init();
        if (scenario == V3_NO_ENGINE || scenario == V3_ENGINE) {
            // the design is found from the identity; the token job needs the ENGINE bit; no v2 GEMV jobs on v3
            assert(result == 0 && v3_design == SOC_V3_DESIGN_A16Q4);
            assert(soc_accel_dev_v3_design() == (scenario == V3_ENGINE ? SOC_V3_DESIGN_A16Q4 : 0u));
            assert(soc_accel_dev_prepare(&result, 34, 1, 32) == -1);
            cleanup();
            // cleanup() is the exit handler and leaves its state; the next scenario needs a fresh one
            v3_design = 0, v3_engine = false, n_buffers = 0, reg_mapping = NULL, regs = NULL, fd = -1;
        } else if (scenario == SUCCESS) {
            assert(result == 0 && n_buffers == 2 && n_allocs == 2);
            // activations uncached, results read through the cache (#77)
            assert(alloc_flags[0] == 0 && alloc_flags[1] == SOC_ACCEL_ALLOC_CACHEABLE);
            assert(rd(SOC_ACCEL_ROWS) == 0 && rd(SOC_ACCEL_COLS) == 32 && rd(SOC_ACCEL_VECS) == 1);
            assert(rd(SOC_ACCEL_GIE) == 0 && rd(SOC_ACCEL_IER) == 0);
            assert(v3_design == 0 && soc_accel_dev_v3_design() == 0);
            cleanup();
        } else {
            assert(result == -1 && fd == -1 && soc_accel_dev_error()[0]);
        }
        assert(live_maps == 0);
        assert(closes == (scenario == OPEN_FAIL ? 0u : 1u));
    }
    puts("driver initialization: missing device, ABI, mappings, busy/probe timeout, identity, allocation, DMA range, cleanup PASS");
    puts("v3 identity: design from HW_CAPS, ENGINE bit, unknown design refused, no v2 jobs on v3 PASS");
    return 0;
}
