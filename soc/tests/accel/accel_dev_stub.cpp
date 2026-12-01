// Host stub of accel_test (#18): the HLS kernel (soc/hls/gemv/soc_gemv.cpp) in C simulation, over an
// emulated DDR and register file, so the test itself can be checked on LRC before it runs on the board.
// Starting a job runs it to completion at once; AP_CTRL then reads idle and done. Built for one core
// (ACCEL_STUB_CORE, a name from accel_core.h, default v2), whose records size the spans copied in and out.
#include "accel_core.h"
#include "accel_dev.h"

#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include <vector>

#include "soc_gemv.h"

/* #125: A16Q4's top has the weight reader's master (memw) last, the same DDR as mem. */
#ifdef SOC_GEMV_HAS_MEMW
#    define CALL_GEMV(m, ...) soc_gemv(m, __VA_ARGS__, m)
#else
#    define CALL_GEMV(m, ...) soc_gemv(m, __VA_ARGS__)
#endif

// The emulated DDR: buffers are handed out from STUB_BASE upwards. A base above 0 catches a test that
// passes CPU offsets where bus addresses belong.
static const uint32_t STUB_BASE  = 0x10000000u;
static const size_t   STUB_BYTES = (size_t) 1 << 30;

static uint8_t * ddr;
static size_t    ddr_used;
static uint32_t  regs[SOC_ACCEL_MAP_SIZE / 4];
#ifndef ACCEL_STUB_CORE
#    define ACCEL_STUB_CORE "v2"
#endif
static const accel_core * core = accel_core_find(ACCEL_STUB_CORE);

int accel_dev_open(char * err, size_t errlen) {
    if (!core) {
        snprintf(err, errlen, "stub built for an unknown core %s", ACCEL_STUB_CORE);
        return -1;
    }
    void * m = mmap(NULL, STUB_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m == MAP_FAILED) {
        snprintf(err, errlen, "cannot reserve the emulated DDR");
        return -1;
    }
    ddr               = (uint8_t *) m;
    regs[SOC_ACCEL_AP_CTRL / 4] = SOC_ACCEL_AP_IDLE;
    printf("device: host stub, HLS kernel in C simulation, emulated DDR at 0x%08x\n", STUB_BASE);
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

static uint8_t * cpu_of(uint64_t bus) {
    return ddr + (bus - STUB_BASE);
}

static std::vector<soc_beat_t> beats; // beats[i] is bus address STUB_BASE + 16 * i

// Byte range [lo, hi) of the emulated DDR into the beat array and back (whole beats).
static void to_beats(uint64_t lo, uint64_t hi) {
    for (uint64_t a = lo & ~15ull; a < hi; a += 16) {
        const uint8_t * p = cpu_of(a);
        soc_beat_t &    b = beats[(a - STUB_BASE) / 16];
        for (int k = 0; k < 16; k++) {
            b(8 * k + 7, 8 * k) = p[k];
        }
    }
}

static void from_beats(uint64_t lo, uint64_t hi) {
    for (uint64_t a = lo & ~15ull; a < hi; a += 16) {
        uint8_t *          p = cpu_of(a);
        const soc_beat_t & b = beats[(a - STUB_BASE) / 16];
        for (int k = 0; k < 16; k++) {
            p[k] = (uint8_t) b(8 * k + 7, 8 * k).to_uint();
        }
    }
}

static void run_job(void) {
    const uint32_t rows = regs[SOC_ACCEL_ROWS / 4], cols = regs[SOC_ACCEL_COLS / 4];
    const uint32_t w = regs[SOC_ACCEL_W_ADDR / 4], act = regs[SOC_ACCEL_ACT_ADDR / 4];
    const uint32_t res = regs[SOC_ACCEL_RES_ADDR / 4], flags = regs[SOC_ACCEL_FLAGS / 4];
    const uint32_t vecs = regs[SOC_ACCEL_VECS / 4];
    uint32_t       hw_version = 0, hw_caps = 0, ret;
    const uint64_t top = STUB_BASE + ddr_used;
    if (core->design && (flags & SOC_V3_FLAG_TOKEN) && soc_v3_check_token(rows, cols, vecs, w, act, res, flags) == SOC_ACCEL_OK &&
        w >= STUB_BASE && (uint64_t) w + 512 <= top && act >= STUB_BASE && (uint64_t) act + SOC_V3_KV_BYTES <= top &&
        res >= STUB_BASE && (uint64_t) res + SOC_V3_LOGITS_BYTES <= top) {
        /* token job (INTERFACE.md 11.5): the image (its header gives the size), the KV cache and the logits in,
         * the KV cache and the logits back out */
        uint32_t image_bytes;
        memcpy(&image_bytes, cpu_of(w) + 52, 4);
        const uint64_t img_end = (uint64_t) w + image_bytes > top ? top : (uint64_t) w + image_bytes;
        if (beats.size() < ddr_used / 16) {
            beats.resize(ddr_used / 16);
        }
        to_beats(w, img_end);
        to_beats(act, act + SOC_V3_KV_BYTES);
        to_beats(res, res + SOC_V3_LOGITS_BYTES);
        ret = CALL_GEMV(beats.data() - STUB_BASE / 16, rows, cols, w, act, res, 0, 0, flags, vecs, &hw_version, &hw_caps);
        from_beats(act, act + SOC_V3_KV_BYTES);
        from_beats(res, res + SOC_V3_LOGITS_BYTES);
        regs[SOC_ACCEL_AP_RETURN / 4]  = ret;
        regs[SOC_ACCEL_HW_VERSION / 4] = hw_version;
        regs[SOC_ACCEL_HW_CAPS / 4]    = hw_caps;
        return;
    }

    if (rows == 0 || soc_gemv_check(rows, cols, vecs, w, act, res, flags) != SOC_ACCEL_OK) {
        // Probe or refused job: the kernel touches no memory, so it gets a one-beat dummy.
        std::vector<soc_beat_t> dummy(1);
        ret = CALL_GEMV(dummy.data(), rows, cols, w, act, res, regs[SOC_ACCEL_CT_ADDR / 4],
                       regs[SOC_ACCEL_CT_LEN / 4], flags, vecs, &hw_version, &hw_caps);
    } else {
        // One beat array for the whole emulated DDR, kept across jobs. Per job only its three spans are
        // copied in byte for byte (little-endian, like the AXI bus); the result arrays with the 64 bytes
        // after them, and the activations, are copied back, so a write outside the results shows up.
        const uint64_t act_end = (uint64_t) act + core_act_bytes(core, cols, vecs);
        const uint64_t res_end = (uint64_t) res + SOC_ACCEL_RESULTS_BYTES(rows, vecs);
        const uint64_t w_end   = (uint64_t) w + core_span(core, rows, cols);
        const uint64_t top     = STUB_BASE + ddr_used;
        if (w < STUB_BASE || act < STUB_BASE || res < STUB_BASE || w_end > top || act_end > top || res_end + 64 > top) {
            fprintf(stderr, "stub: job touches memory outside the allocated buffers\n");
            regs[SOC_ACCEL_AP_RETURN / 4] = 0xdeadbeef;
            return;
        }
        if (beats.size() < ddr_used / 16) {
            beats.resize(ddr_used / 16);
        }
        to_beats(w, w_end);
        to_beats(act, act_end);
        to_beats(res, res_end + 64);
        // The kernel indexes mem[addr / 16] with bus addresses; shift the base so STUB_BASE is beats[0].
        ret = CALL_GEMV(beats.data() - STUB_BASE / 16, rows, cols, w, act, res, regs[SOC_ACCEL_CT_ADDR / 4],
                       regs[SOC_ACCEL_CT_LEN / 4], flags, vecs, &hw_version, &hw_caps);
        from_beats(res, res_end + 64);
        from_beats(act, act_end);
    }
    regs[SOC_ACCEL_AP_RETURN / 4]  = ret;
    regs[SOC_ACCEL_HW_VERSION / 4] = hw_version;
    regs[SOC_ACCEL_HW_CAPS / 4]    = hw_caps;
}

uint32_t accel_rd(uint32_t off) {
    const uint32_t v = regs[off / 4];
    if (off == SOC_ACCEL_AP_CTRL) {
        regs[off / 4] &= ~(SOC_ACCEL_AP_DONE | SOC_ACCEL_AP_READY); // clear on read, as in the IP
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
    return "host stub (HLS kernel of core " ACCEL_STUB_CORE ", C simulation)";
}
