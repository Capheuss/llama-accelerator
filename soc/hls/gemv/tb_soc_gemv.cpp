/* Testbench for soc_gemv(): every result of every vector bit exact against the golden model
 * (soc_gemv_hw_job), every error code and their order, no memory touched outside the result area,
 * HW_VERSION and HW_CAPS on every job.
 *
 *   tb_soc_gemv [quick | perf64 | perf896 | perf4864 | perf896v8] [vector files...]
 *     (none)    full set: every model shape at 1 and several vectors, edge cases, errors, and any vector files
 *     quick     small set for co-simulation (scaled-down row counts)
 *     perf<cols>   one 64-row single-vector job, to read cycles per row from the co-simulation report
 *     perf896v8    the same at 896 columns with 8 vectors
 * A first argument that is not one of these modes is a vector file (an unreadable one fails).
 * Exit status 0 only if every job passed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "gemv_q8_0.h"
#include "soc_gemv.h"

static const uint32_t ACT_ADDR = 0x100;       /* not 4 KB aligned: records need not be */
static const uint32_t GUARD    = 0xA5;        /* fill byte for memory the job must not write */
static const uint32_t DDR_TOP   = (uint32_t) SOC_ACCEL_DDR_TOP;
static const uint32_t RANGE_TOP = DDR_TOP - 16u; /* last 16-byte aligned address below DDR_TOP */

static int g_jobs, g_fail;

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}

/* Random normal FP16 scale, like ggml's: positive or negative, exponent 2^-14 .. 2^-1. */
static uint16_t rnd_scale(void) {
    return (uint16_t) (((rnd() & 1) << 15) | ((1 + rnd() % 14) << 10) | (rnd() & 0x3ff));
}

struct job_t {
    uint32_t rows, cols, vecs;
    std::vector<uint8_t> w; /* rows records */
    std::vector<uint8_t> a; /* vecs records */
};

static void random_job(job_t & j, uint32_t rows, uint32_t cols, uint32_t vecs, int vmin, int vmax) {
    const uint32_t rb = SOC_ACCEL_RECORD_BYTES(cols), sb = SOC_ACCEL_SCALE_BYTES(cols), nb = cols / 32;
    j.rows = rows;
    j.cols = cols;
    j.vecs = vecs;
    j.w.assign((size_t) rows * rb, 0);
    j.a.assign((size_t) vecs * rb, 0);
    for (uint32_t r = 0; r < rows + vecs; r++) {
        uint8_t * rec = r < rows ? &j.w[(size_t) r * rb] : &j.a[(size_t) (r - rows) * rb];
        for (uint32_t b = 0; b < nb; b++) {
            const uint16_t d = rnd_scale();
            rec[2 * b]       = (uint8_t) d;
            rec[2 * b + 1]   = (uint8_t) (d >> 8);
        }
        for (uint32_t c = 0; c < cols; c++) {
            rec[sb + c] = (uint8_t) (int8_t) (vmin + (int) (rnd() % (uint32_t) (vmax - vmin + 1)));
        }
    }
}

/* Lab 2 edge cases, one vector per activation scale: row i has weight scale scales[i]; block b has
 * the value pair vals[b], so every row meets every pair. 6 blocks, fewer than SOC_ACCEL_NACC. */
static void edge_job(job_t & j, const uint16_t * act_scales, uint32_t vecs) {
    static const uint16_t scales[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x2004, 0x7bff, 0xfbff,
    };
    static const int vals[][2] = { { 0, 0 }, { 127, 127 }, { -128, -128 }, { -128, 127 }, { 1, 1 }, { -1, 1 } };
    const uint32_t   nv = sizeof(vals) / sizeof(vals[0]), ns = sizeof(scales) / sizeof(scales[0]);
    const uint32_t   cols = 32 * nv, rb = SOC_ACCEL_RECORD_BYTES(cols), sb = SOC_ACCEL_SCALE_BYTES(cols);
    j.rows = ns;
    j.cols = cols;
    j.vecs = vecs;
    j.w.assign((size_t) ns * rb, 0);
    j.a.assign((size_t) vecs * rb, 0);
    for (uint32_t r = 0; r < ns + vecs; r++) {
        uint8_t *      rec = r < ns ? &j.w[(size_t) r * rb] : &j.a[(size_t) (r - ns) * rb];
        const uint16_t d   = r < ns ? scales[r] : act_scales[r - ns];
        for (uint32_t b = 0; b < nv; b++) {
            rec[2 * b]     = (uint8_t) d;
            rec[2 * b + 1] = (uint8_t) (d >> 8);
            memset(&rec[sb + 32 * b], vals[b][r < ns ? 0 : 1] & 0xff, 32);
        }
    }
}

static int load_vectors(job_t & j, const char * path) {
    FILE *              f = fopen(path, "rb");
    soc_gemv_vec_header h;
    if (!f || fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, SOC_GEMV_VEC_MAGIC, 8) != 0) {
        if (f) {
            fclose(f);
        }
        return 0;
    }
    const uint32_t rb = SOC_ACCEL_RECORD_BYTES(h.cols);
    j.rows            = h.rows;
    j.cols            = h.cols;
    j.vecs            = 1;
    j.w.resize((size_t) h.rows * rb);
    j.a.resize(rb);
    const int ok = fread(j.w.data(), rb, h.rows, f) == h.rows && fread(j.a.data(), rb, 1, f) == 1;
    fclose(f);
    return ok;
}

/* Byte-addressed view of the beat array, little-endian like the AXI bus. */
static void put_bytes(std::vector<soc_beat_t> & mem, uint64_t addr, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const uint64_t a = addr + i;
        mem[a / 16](8 * (a % 16) + 7, 8 * (a % 16)) = p[i];
    }
}

static uint8_t get_byte(const std::vector<soc_beat_t> & mem, uint64_t a) {
    return (uint8_t) mem[a / 16](8 * (a % 16) + 7, 8 * (a % 16)).to_uint();
}

static void report(const char * what, uint32_t rows, uint32_t cols, uint32_t vecs, int ok, const char * detail) {
    g_jobs++;
    if (!ok) {
        g_fail++;
    }
    if (!ok || getenv("TB_VERBOSE")) {
        printf("%-4s %-34s rows %6u cols %4u vecs %u %s\n", ok ? "ok" : "FAIL", what, rows, cols, vecs, detail);
    }
}

/* HW_CAPS spelled out field by field, so a wrong SOC_GEMV_CAPS cannot pass by matching itself. */
static void check_regs(uint32_t ver, uint32_t caps, int * ok) {
    if (ver != SOC_ACCEL_VERSION || caps != SOC_GEMV_CAPS || (caps & SOC_ACCEL_CAP_XLATE) != 0 ||
        SOC_ACCEL_CAP_NACC_LOG2(caps) != SOC_ACCEL_NACC_LOG2 || (1u << SOC_ACCEL_CAP_NACC_LOG2(caps)) != SOC_ACCEL_NACC ||
        SOC_ACCEL_CAP_MAX_VECS(caps) != SOC_ACCEL_MAX_VECS || SOC_ACCEL_CAP_MAX_BLOCKS(caps) != SOC_ACCEL_MAX_BLOCKS) {
        *ok = 0;
    }
}

/* Run one valid job and compare every result of every vector with the golden model, bit for bit. */
static void run_job(const char * what, const job_t & j) {
    const uint32_t rb       = SOC_ACCEL_RECORD_BYTES(j.cols);
    const uint32_t res_addr = SOC_ACCEL_ROUND_UP(ACT_ADDR + j.vecs * rb, 16u) + 0x40;
    const uint32_t res_len  = (uint32_t) SOC_ACCEL_RESULTS_BYTES(j.rows, j.vecs);
    const uint32_t w_addr   = SOC_ACCEL_ROUND_UP(res_addr + res_len, 16u) + 0x30; /* crosses 4 KB inside bursts */
    const uint64_t end      = (uint64_t) w_addr + (uint64_t) j.rows * rb + 0x100;
    const size_t   beats    = (size_t) ((end + 15) / 16) > SOC_GEMV_COSIM_BEATS ? (size_t) ((end + 15) / 16)
                                                                                : (size_t) SOC_GEMV_COSIM_BEATS;
    std::vector<soc_beat_t> mem(beats);
    soc_beat_t              guard = 0;
    for (int i = 0; i < 16; i++) {
        guard(8 * i + 7, 8 * i) = GUARD;
    }
    for (size_t i = 0; i < beats; i++) {
        mem[i] = guard;
    }
    put_bytes(mem, ACT_ADDR, j.a.data(), j.a.size());
    put_bytes(mem, w_addr, j.w.data(), j.w.size());
    const std::vector<soc_beat_t> before = mem; /* guard, activation and weights as written */

    std::vector<float> want((size_t) SOC_GEMV_RES_STRIDE(j.rows) * j.vecs);
    soc_gemv_hw_job(j.rows, j.cols, j.vecs, j.w.data(), j.a.data(), want.data());

    uint32_t       ver = 0, caps = 0;
    const uint32_t rc  = soc_gemv(mem.data(), j.rows, j.cols, w_addr, ACT_ADDR, res_addr, 0, 0, 0, j.vecs, &ver, &caps);
    int            ok  = rc == SOC_ACCEL_OK;
    check_regs(ver, caps, &ok);

    /* Array v at res_addr + v * SOC_ACCEL_RESULT_BYTES(rows); only its first 4 * rows bytes are defined (INTERFACE.md 3.4).
     * The interleaved experiment (SOC_GEMV_RES_MODE 2) puts (r, v) at float r * vecs + v instead. */
    uint32_t bad = 0, first_bad = 0, first_vec = 0;
    for (uint32_t v = 0; v < j.vecs; v++) {
        for (uint32_t r = 0; r < j.rows; r++) {
            uint32_t got = 0, exp;
            for (int b = 0; b < 4; b++) {
                got |= (uint32_t) get_byte(mem, res_addr + 4ull * SOC_GEMV_RES_INDEX(j.rows, j.vecs, v, r) + b) << (8 * b);
            }
            memcpy(&exp, &want[(size_t) SOC_GEMV_RES_STRIDE(j.rows) * v + r], 4);
            if (got != exp) {
                if (bad++ == 0) {
                    first_bad = r;
                    first_vec = v;
                }
            }
        }
    }
    /* Nothing outside [res_addr, res_addr + res_len) may change: not the guard, and not the
     * activation or weights either (e.g. a result address bug landing in w[] after it was read).
     * Whole beats are compared; bytes only in the beats the result range touches. */
    uint64_t       touched = 0;
    const uint64_t res_end = (uint64_t) res_addr + res_len;
    for (size_t i = 0; i < beats; i++) {
        const uint64_t lo = 16ull * i, hi = lo + 16;
        if (hi <= res_addr || lo >= res_end) {
            if (mem[i] != before[i]) {
                for (int b = 0; b < 16; b++) {
                    touched += mem[i](8 * b + 7, 8 * b) != before[i](8 * b + 7, 8 * b);
                }
            }
        } else if (lo < res_addr || hi > res_end) {
            for (uint64_t a = lo; a < hi; a++) {
                if ((a < res_addr || a >= res_end) && get_byte(mem, a) != get_byte(before, a)) {
                    touched++;
                }
            }
        }
    }
    ok = ok && bad == 0 && touched == 0;
    char detail[160];
    snprintf(detail, sizeof(detail), "rc %u, %u of %u results differ (first row %u vector %u), %llu stray bytes", rc,
             bad, j.rows * j.vecs, first_bad, first_vec, (unsigned long long) touched);
    report(what, j.rows, j.cols, j.vecs, ok, detail);
}

/* A job that must fail with `want` (or a probe that must pass) and touch no memory. */
static void run_error(const char * what, uint32_t want, uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w_addr,
                      uint32_t act_addr, uint32_t res_addr, uint32_t flags) {
    std::vector<soc_beat_t> mem(SOC_GEMV_COSIM_BEATS);
    for (size_t i = 0; i < mem.size(); i++) {
        mem[i] = soc_beat_t(i * 0x9E3779B97F4A7C15ull);
    }
    const std::vector<soc_beat_t> before = mem;
    uint32_t                      ver = 0, caps = 0;
    const uint32_t rc = soc_gemv(mem.data(), rows, cols, w_addr, act_addr, res_addr, 0, 0, flags, vecs, &ver, &caps);
    int ok = rc == want && soc_gemv_check(rows, cols, vecs, w_addr, act_addr, res_addr, flags) == want;
    check_regs(ver, caps, &ok);
    ok = ok && mem == before;
    char detail[80];
    snprintf(detail, sizeof(detail), "rc %u, want %u", rc, want);
    report(what, rows, cols, vecs, ok, detail);
}

static void errors(void) {
    const uint32_t A = ACT_ADDR, R = 0x2000, W = 0x4000, V = SOC_ACCEL_MAX_VECS;
    run_error("probe (rows 0)", SOC_ACCEL_OK, 0, 32, 1, 0, 0, 0, 0);
    run_error("probe, cols not checked", SOC_ACCEL_OK, 0, 0, 1, 0, 0, 0, 0);
    run_error("probe, vecs not checked", SOC_ACCEL_OK, 0, 32, 0, 0, 0, 0, 0);
    run_error("probe, vecs above max not checked", SOC_ACCEL_OK, 0, 32, V + 1, 0, 0, 0, 0);
    run_error("flags: XLATE (not in v1)", SOC_ACCEL_ERR_FLAGS, 4, 64, 1, W, A, R, SOC_ACCEL_FLAG_XLATE);
    run_error("flags: reserved bit", SOC_ACCEL_ERR_FLAGS, 4, 64, 1, W, A, R, 1u << 31);
    run_error("flags before cols", SOC_ACCEL_ERR_FLAGS, 4, 33, 1, W, A, R, 2);
    run_error("flags before vecs", SOC_ACCEL_ERR_FLAGS, 4, 64, 0, W, A, R, 2);
    run_error("cols 0", SOC_ACCEL_ERR_COLS, 4, 0, 1, W, A, R, 0);
    run_error("cols not a multiple of 32", SOC_ACCEL_ERR_COLS, 4, 48, 1, W, A, R, 0);
    run_error("cols above max", SOC_ACCEL_ERR_COLS, 4, SOC_ACCEL_MAX_COLS + 32, 1, W, A, R, 0);
    run_error("cols before rows", SOC_ACCEL_ERR_COLS, SOC_ACCEL_MAX_ROWS + 1, 40, 1, W, A, R, 0);
    run_error("cols before vecs", SOC_ACCEL_ERR_COLS, 4, 40, 0, W, A, R, 0);
    run_error("rows above max", SOC_ACCEL_ERR_ROWS, SOC_ACCEL_MAX_ROWS + 1, 64, 1, W, A, R, 0);
    run_error("rows before vecs", SOC_ACCEL_ERR_ROWS, SOC_ACCEL_MAX_ROWS + 1, 64, 0, W, A, R, 0);
    run_error("rows before align", SOC_ACCEL_ERR_ROWS, 0xFFFFFFFFu, 64, 1, W + 1, A, R, 0);
    run_error("vecs 0", SOC_ACCEL_ERR_VECS, 4, 64, 0, W, A, R, 0);
    run_error("vecs above max", SOC_ACCEL_ERR_VECS, 4, 64, V + 1, W, A, R, 0);
    run_error("vecs 2^32 - 1", SOC_ACCEL_ERR_VECS, 4, 64, 0xFFFFFFFFu, W, A, R, 0);
    run_error("vecs before align", SOC_ACCEL_ERR_VECS, 4, 64, 0, W + 8, A, R, 0);
    run_error("vecs before range", SOC_ACCEL_ERR_VECS, 4, 64, V + 1, RANGE_TOP, A, R, 0);
    run_error("w_addr unaligned", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W + 8, A, R, 0);
    run_error("act_addr unaligned", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W, A + 4, R, 0);
    run_error("res_addr unaligned", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W, A, R + 2, 0);
    run_error("probe still checks align", SOC_ACCEL_ERR_ALIGN, 0, 32, 1, 1, 0, 0, 0);
    run_error("align before range", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, RANGE_TOP + 1, A, R, 0);
    run_error("weights pass DDR top", SOC_ACCEL_ERR_RANGE, 4, 64, 1, RANGE_TOP - 0x100, A, R, 0);
    run_error("weights above DDR top", SOC_ACCEL_ERR_RANGE, 4, 64, 1, 0xFFFFFFF0u, A, R, 0);
    run_error("weights pass DDR top, huge job", SOC_ACCEL_ERR_RANGE, SOC_ACCEL_MAX_ROWS, SOC_ACCEL_MAX_COLS, 1, W, A, R, 0);
    run_error("activation passes DDR top", SOC_ACCEL_ERR_RANGE, 4, 64, 1, W, RANGE_TOP - 0x30, R, 0);
    run_error("activations pass DDR top (vecs)", SOC_ACCEL_ERR_RANGE, 4, 64, 2, W, DDR_TOP - 80, R, 0);
    run_error("results pass DDR top", SOC_ACCEL_ERR_RANGE, 8, 64, 1, W, A, RANGE_TOP, 0);
    run_error("results pass DDR top (vecs)", SOC_ACCEL_ERR_RANGE, 4, 64, 2, W, A, RANGE_TOP, 0);
    /* Buffers that end exactly at DDR_TOP are valid. Checked without running them: the job would read there. */
    const int edge_ok = soc_gemv_check(4, 64, 1, DDR_TOP - 4 * 80, A, R, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, 1, W, DDR_TOP - 80, R, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, 1, W, A, RANGE_TOP, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(5, 64, 1, W, A, RANGE_TOP, 0) == SOC_ACCEL_ERR_RANGE &&
                        soc_gemv_check(4, 64, V, W, DDR_TOP - V * 80, R, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, V, W, DDR_TOP - V * 80 + 16, R, 0) == SOC_ACCEL_ERR_RANGE &&
                        soc_gemv_check(4, 64, V, W, A, DDR_TOP - V * 16, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, V, W, A, DDR_TOP - V * 16 + 16, 0) == SOC_ACCEL_ERR_RANGE;
    report("check: buffers ending at DDR top", 4, 64, V, edge_ok, "");
    run_error("probe has no range", SOC_ACCEL_OK, 0, 64, 1, RANGE_TOP, RANGE_TOP, RANGE_TOP, 0);
}

static void edge_cases(void) {
    static const uint16_t act_scales[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x2004, 0x7bff, 0xfbff,
    };
    const uint32_t n = sizeof(act_scales) / sizeof(act_scales[0]);
    for (uint32_t i = 0; i < n; i++) {
        job_t j;
        edge_job(j, &act_scales[i], 1);
        run_job("edge: scale pairs x extreme values", j);
    }
    /* The same scales as the vectors of multi-vector jobs: max_vecs, then the rest. */
    for (uint32_t i = 0; i < n; i += SOC_ACCEL_MAX_VECS) {
        job_t j;
        edge_job(j, &act_scales[i], n - i < SOC_ACCEL_MAX_VECS ? n - i : SOC_ACCEL_MAX_VECS);
        run_job("edge: scale pairs, multi-vector", j);
    }
    /* Every FP16 subnormal and zero, both signs, as a weight scale (one row each) and, through
     * the activation, against scale 1.0: the subnormal decode is exhaustive. */
    job_t          j;
    const uint32_t cols = 32, rb = SOC_ACCEL_RECORD_BYTES(cols), sb = SOC_ACCEL_SCALE_BYTES(cols);
    j.rows = 2048;
    j.cols = cols;
    j.vecs = 1;
    j.w.assign((size_t) j.rows * rb, 0);
    j.a.assign(rb, 0);
    for (uint32_t r = 0; r <= j.rows; r++) {
        uint8_t *      rec = r < j.rows ? &j.w[(size_t) r * rb] : &j.a[0];
        const uint16_t d   = r < j.rows ? (uint16_t) (((r & 1024) << 5) | (r & 1023)) : 0x3c00;
        rec[0]             = (uint8_t) d;
        rec[1]             = (uint8_t) (d >> 8);
        for (uint32_t c = 0; c < cols; c++) {
            rec[sb + c] = (uint8_t) (int8_t) (r < j.rows ? 1 + (int) (c % 3) : -1 - (int) (c % 5));
        }
    }
    run_job("edge: every subnormal weight scale", j);
}

int main(int argc, char ** argv) {
    /* Exact names only: anything else is a vector file, so a typo such as perf869 fails to load
     * instead of quietly running the full set. */
    static const struct {
        const char * name;
        uint32_t     perf_cols; /* 0: not a perf mode */
        uint32_t     perf_vecs;
    } modes[] = { { "quick", 0, 0 },        { "perf64", 64, 1 },     { "perf896", 896, 1 },
                  { "perf4864", 4864, 1 }, { "perf896v8", 896, 8 } };
    const char * mode      = "full";
    uint32_t     perf_cols = 0, perf_vecs = 1;
    int          first_file = 1;
    for (const auto & m : modes) {
        if (argc > 1 && !strcmp(argv[1], m.name)) {
            mode       = m.name;
            perf_cols  = m.perf_cols;
            perf_vecs  = m.perf_vecs;
            first_file = 2;
        }
    }
    printf("soc_gemv testbench: mode %s, SOC_ACCEL_NACC %u, SOC_ACCEL_MAX_COLS %u, SOC_ACCEL_MAX_VECS %u\n", mode,
           SOC_ACCEL_NACC, SOC_ACCEL_MAX_COLS, SOC_ACCEL_MAX_VECS);
    job_t j;

    if (perf_cols != 0) {
        random_job(j, 64, perf_cols, perf_vecs, -127, 127);
        run_job("perf", j);
    } else if (!strcmp(mode, "quick")) {
        static const uint32_t shapes[][3] = {
            { 5, 32, 1 },   { 3, 64, 1 },  { 7, 224, 1 },  { 4, 256, 1 },  { 2, 288, 1 }, { 9, 896, 1 },
            { 3, 4864, 1 }, { 2, 5120, 1 }, { 1, 896, 1 }, { 5, 32, 8 },   { 6, 64, 3 },  { 9, 896, 8 },
            { 7, 896, 2 },  { 4, 2560, 5 }, { 2, 5120, 8 }, { 1, 896, 7 },
        };
        for (const auto & s : shapes) {
            random_job(j, s[0], s[1], s[2], -128, 127);
            run_job("random, scaled down", j);
        }
        edge_cases();
        errors();
    } else {
        /* Qwen2.5-0.5B: q/o 896x896, k/v 128x896, gate/up 4864x896, down 896x4864, output 151936x896.
         * Model M (MNN-Pocket-0.3B): q/o 896x896, k/v 128x896, gate/up 2560x896, down 896x2560, output 65536x896.
         * TinyStories-gpt-0.1-3m: cols 64 and 256. Vocabulary-sized rows are scaled down. */
        static const uint32_t shapes[][2] = {
            { 896, 896 }, { 128, 896 }, { 4864, 896 }, { 896, 4864 }, { 4096, 896 }, { 2560, 896 }, { 896, 2560 },
            { 192, 64 },  { 64, 64 },   { 256, 64 },   { 64, 256 },   { 2048, 64 },
            { 1, 32 },    { 2, 32 },    { 3, 96 },     { 5, 224 },    { 6, 256 },  { 7, 288 }, { 3, 5120 }, { 1, 5120 },
        };
        for (const auto & s : shapes) {
            random_job(j, s[0], s[1], 1, -127, 127);
            run_job("random", j);
        }
        /* Prefill: the same shapes with several vectors, every count from 2 to max_vecs somewhere. */
        uint32_t v = 2;
        for (const auto & s : shapes) {
            random_job(j, s[0] > 1024 ? s[0] / 4 : s[0], s[1], v, -127, 127);
            run_job("random, multi-vector", j);
            v = v == SOC_ACCEL_MAX_VECS ? 2 : v + 1;
        }
        for (uint32_t n = 1; n <= SOC_ACCEL_MAX_VECS; n++) {
            random_job(j, 37, 896, n, -128, 127); /* rows not a multiple of 4: each array's last beat is partial */
            run_job("random, rows % 4 != 0", j);
        }
        random_job(j, 300, 896, 1, -128, 127);
        run_job("random with -128", j);
        edge_cases();
        errors();
    }
    for (int i = first_file; i < argc; i++) {
        if (!load_vectors(j, argv[i])) {
            printf("FAIL cannot read %s\n", argv[i]);
            g_fail++;
            continue;
        }
        const char * base = strrchr(argv[i], '/');
        run_job(base ? base + 1 : argv[i], j);
    }
    printf("%d jobs, %d failed\n%s\n", g_jobs, g_fail, g_fail ? "RESULT: FAIL" : "RESULT: PASS");
    return g_fail ? 1 : 0;
}
