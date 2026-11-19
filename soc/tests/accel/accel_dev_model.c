/* Host stand-in for a core that has no kernel yet (#81): the exact golden model as the device, over an
 * emulated DDR and register file, so accel_test's exact mode is checked end to end on LRC. Built for one
 * core (ACCEL_MODEL_CORE, a name from accel_core.h); it runs that core's job checks, writes only the
 * result arrays, and reports the design's HW_VERSION and HW_CAPS (soc_accel_v3.h). */
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "accel_core.h"
#include "accel_dev.h"

#ifndef ACCEL_MODEL_CORE
#error "define ACCEL_MODEL_CORE"
#endif

static const uint32_t STUB_BASE  = 0x10000000u;
static const size_t   STUB_BYTES = (size_t) 1 << 30;

static uint8_t *          ddr;
static size_t             ddr_used;
static uint32_t           regs[SOC_ACCEL_MAP_SIZE / 4];
static const accel_core * core;

int accel_dev_open(char * err, size_t errlen) {
    core = accel_core_find(ACCEL_MODEL_CORE);
    if (!core) {
        snprintf(err, errlen, "model stub built for an unknown core %s", ACCEL_MODEL_CORE);
        return -1;
    }
    void * m = mmap(NULL, STUB_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        snprintf(err, errlen, "cannot reserve the emulated DDR");
        return -1;
    }
    ddr                         = m;
    regs[SOC_ACCEL_AP_CTRL / 4] = SOC_ACCEL_AP_IDLE;
    printf("device: host stub, golden model of core %s (%s), emulated DDR at 0x%08x\n", core->name, core->what,
           STUB_BASE);
    return 0;
}

int accel_dev_alloc(size_t size, accel_buf * b, int cacheable) {
    (void) cacheable;
    size = (size + 4095) & ~(size_t) 4095;
    if (ddr_used + size > STUB_BYTES) {
        return -1;
    }
    b->cpu  = ddr + ddr_used;
    b->bus  = STUB_BASE + (uint32_t) ddr_used;
    b->size = size;
    ddr_used += size;
    return 0;
}

static void run_job(void) {
    const uint32_t rows = regs[SOC_ACCEL_ROWS / 4], cols = regs[SOC_ACCEL_COLS / 4];
    const uint32_t w = regs[SOC_ACCEL_W_ADDR / 4], act = regs[SOC_ACCEL_ACT_ADDR / 4];
    const uint32_t res = regs[SOC_ACCEL_RES_ADDR / 4], flags = regs[SOC_ACCEL_FLAGS / 4];
    const uint32_t vecs = regs[SOC_ACCEL_VECS / 4];
    const uint32_t ret  = core_check(core, rows, cols, vecs, w, act, res, flags);
    regs[SOC_ACCEL_HW_VERSION / 4] = core_version(core);
    regs[SOC_ACCEL_HW_CAPS / 4]    = core_caps(core);
    regs[SOC_ACCEL_AP_RETURN / 4]  = ret;
    if (ret != SOC_ACCEL_OK || rows == 0) {
        return;
    }
    const uint64_t top = STUB_BASE + ddr_used;
    if (w < STUB_BASE || act < STUB_BASE || res < STUB_BASE || w + core_span(core, rows, cols) > top ||
        act + core_act_bytes(core, cols, vecs) > top || res + SOC_ACCEL_RESULTS_BYTES(rows, vecs) > top) {
        fprintf(stderr, "stub: job touches memory outside the allocated buffers\n");
        regs[SOC_ACCEL_AP_RETURN / 4] = 0xdeadbeef;
        return;
    }
    soc_gemv_exact_job_act(core->wfmt, core->act, rows, cols, vecs, ddr + (w - STUB_BASE), ddr + (act - STUB_BASE),
                           (float *) (void *) (ddr + (res - STUB_BASE)));
}

uint32_t accel_rd(uint32_t off) {
    const uint32_t v = regs[off / 4];
    if (off == SOC_ACCEL_AP_CTRL) {
        regs[off / 4] &= ~(SOC_ACCEL_AP_DONE | SOC_ACCEL_AP_READY);
    }
    return v;
}

void accel_wr(uint32_t off, uint32_t v) {
    if (off == SOC_ACCEL_AP_CTRL) {
        if (v & SOC_ACCEL_AP_START) {
            run_job();
            regs[off / 4] = SOC_ACCEL_AP_IDLE | SOC_ACCEL_AP_DONE | SOC_ACCEL_AP_READY;
        }
        return;
    }
    regs[off / 4] = v;
}

void accel_mb(void) {
    __sync_synchronize();
}

const char * accel_dev_name(void) {
    return "host stub (golden model of core " ACCEL_MODEL_CORE ")";
}
