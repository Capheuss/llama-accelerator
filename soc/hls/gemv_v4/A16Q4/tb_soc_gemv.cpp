/* Testbench for the A16Q4 soc_gemv() (#81): every result of every vector bit exact against the exact
 * golden model (soc_gemv_exact_job_act, Q4_0 x A16), every error code and their order, no memory touched
 * outside the result area, HW_VERSION and HW_CAPS on every job.
 *
 *   tb_soc_gemv [quick | perf288 | perf768] [vector files...]
 *     (none)    full set: every accel-lm-5M / tiny-lm-8M shape and others within the v3 limits
 *               (soc_accel_v3.h: 768 columns, 4,096 rows, one vector), edge cases, errors, vector files
 *     quick     small set for co-simulation
 *     perf<cols>   one 64-row job, for cycles per row in the co-simulation report
 *     debug     the subnormal and smallest-normal rows an NVEC = 1 build once rounded wrong only in RTL
 *     sweep     the rounding sweep: the accumulator's leading bit through every position, ties included
 * Vector files: SOCGEMV2 with Q4_0 weights and A16 activations (soc/golden/vectors-a16/), run one vector
 * per job; their stored exact results must equal the golden model too. Exit status 0 only if every job
 * passed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "engine.h"
#include "gemv_exact.h"
#include "gemv_q8_0.h"
#include "engine_core.h"
#include "soc_gemv.h"

static const uint32_t ACT_ADDR  = 0x100;
static const uint32_t GUARD     = 0xA5;
static const uint32_t DDR_TOP   = (uint32_t) SOC_ACCEL_DDR_TOP;
static const uint32_t RANGE_TOP = DDR_TOP - 16u;

static int g_jobs, g_fail;

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}

static uint16_t rnd_scale(void) {
    return (uint16_t) (((rnd() & 1) << 15) | ((1 + rnd() % 14) << 10) | (rnd() & 0x3ff));
}

/* Mostly norm-output exponents, a quarter anywhere in range. */
static int rnd_exp(void) {
    return (rnd() % 4) ? -14 + (int) (rnd() % 6)
                       : SOC_A16_EXP_MIN + (int) (rnd() % (uint32_t) (SOC_A16_EXP_MAX - SOC_A16_EXP_MIN + 1));
}

static uint32_t wrec(uint32_t cols) {
    return SOC_Q4_0_RECORD_BYTES(cols);
}

static uint32_t arec(uint32_t cols) {
    return SOC_A16_RECORD_BYTES(cols);
}

struct job_t {
    uint32_t             rows, cols, vecs;
    std::vector<uint8_t> w;      /* rows Q4_0 records */
    std::vector<uint8_t> a;      /* vecs A16 records */
    std::vector<float>   stored; /* vector files: their exact results, vector-major */
};

static void put_wval(uint8_t * rec, uint32_t cols, uint32_t i, int v) {
    const uint32_t k    = i % 32;
    uint8_t *      byte = rec + SOC_ACCEL_SCALE_BYTES(cols) + 16 * (i / 32) + k % 16;
    const uint8_t  n    = (uint8_t) ((v + 8) & 0xf);
    *byte               = k < 16 ? (uint8_t) ((*byte & 0xf0) | n) : (uint8_t) ((*byte & 0x0f) | (n << 4));
}

static void put_aval(uint8_t * rec, uint32_t cols, uint32_t i, int v) {
    const uint16_t u                         = (uint16_t) (int16_t) v;
    rec[SOC_A16_EXP_BYTES(cols) + 2 * i]     = (uint8_t) u;
    rec[SOC_A16_EXP_BYTES(cols) + 2 * i + 1] = (uint8_t) (u >> 8);
}

static void put_scale(uint8_t * rec, uint32_t b, uint16_t d) {
    rec[2 * b]     = (uint8_t) d;
    rec[2 * b + 1] = (uint8_t) (d >> 8);
}

static void job_init(job_t & j, uint32_t rows, uint32_t cols, uint32_t vecs) {
    j.rows = rows;
    j.cols = cols;
    j.vecs = vecs;
    j.w.assign((size_t) rows * wrec(cols), 0);
    j.a.assign((size_t) vecs * arec(cols), 0);
    j.stored.clear();
}

/* full: activations over the whole int16 range, -32768 included. */
static void random_job(job_t & j, uint32_t rows, uint32_t cols, uint32_t vecs, int full) {
    const uint32_t nb = cols / 32;
    job_init(j, rows, cols, vecs);
    for (uint32_t r = 0; r < rows; r++) {
        uint8_t * rec = &j.w[(size_t) r * wrec(cols)];
        for (uint32_t b = 0; b < nb; b++) {
            put_scale(rec, b, rnd_scale());
        }
        for (uint32_t c = 0; c < cols / 2; c++) {
            rec[SOC_ACCEL_SCALE_BYTES(cols) + c] = (uint8_t) rnd();
        }
    }
    for (uint32_t v = 0; v < vecs; v++) {
        uint8_t * rec = &j.a[(size_t) v * arec(cols)];
        for (uint32_t b = 0; b < nb; b++) {
            rec[b] = (uint8_t) (int8_t) rnd_exp();
        }
        for (uint32_t c = 0; c < cols; c++) {
            put_aval(rec, cols, c, full ? (int) (rnd() % 65536) - 32768 : (int) (rnd() % 65535) - 32767);
        }
    }
}

/* Lab 2 edge cases adapted: row i has weight scale scales[i], block b the value pair vals[b]; vector v
 * has activation exponent exps[first + v]. */
static const uint16_t edge_scales[] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x2004, 0x7bff, 0xfbff,
};
static const int edge_exps[] = { SOC_A16_EXP_MIN, SOC_A16_EXP_MIN + 1, -24, -15, -11, -1, 0, 1, SOC_A16_EXP_MAX - 1,
                                 SOC_A16_EXP_MAX };
#define N_EDGE_EXPS (sizeof(edge_exps) / sizeof(edge_exps[0]))

static void edge_job(job_t & j, uint32_t first, uint32_t vecs) {
    static const int vals[][2] = { { 0, 0 }, { 7, 32767 }, { -8, -32768 }, { -8, 32767 }, { 1, 1 }, { -1, 1 } };
    const uint32_t   nv = sizeof(vals) / sizeof(vals[0]), ns = sizeof(edge_scales) / sizeof(edge_scales[0]);
    const uint32_t   cols = 32 * nv;
    job_init(j, ns, cols, vecs);
    for (uint32_t r = 0; r < ns; r++) {
        uint8_t * rec = &j.w[(size_t) r * wrec(cols)];
        for (uint32_t b = 0; b < nv; b++) {
            put_scale(rec, b, edge_scales[r]);
            for (uint32_t k = 0; k < 32; k++) {
                put_wval(rec, cols, 32 * b + k, vals[b][0]);
            }
        }
    }
    for (uint32_t v = 0; v < vecs; v++) {
        uint8_t * rec = &j.a[(size_t) v * arec(cols)];
        for (uint32_t b = 0; b < nv; b++) {
            rec[b] = (uint8_t) (int8_t) edge_exps[first + v];
            for (uint32_t k = 0; k < 32; k++) {
                put_aval(rec, cols, 32 * b + k, vals[b][1]);
            }
        }
    }
}

static int load_vectors(job_t & j, const char * path) {
    FILE *               f = fopen(path, "rb");
    soc_gemv_vec2_header h;
    if (!f || fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, SOC_GEMV_VEC2_MAGIC, 8) != 0 ||
        h.fmt != SOC_FMT_Q4_0 || h.act_fmt != SOC_ACT_A16 || h.rows == 0 || h.cols == 0 || h.cols % 32 ||
        h.cols > SOC_V3_MAX_COLS || h.rows > SOC_V3_MAX_ROWS || h.vecs == 0 || h.vecs > SOC_ACCEL_MAX_VECS) {
        if (f) {
            fclose(f);
        }
        return 0;
    }
    job_init(j, h.rows, h.cols, h.vecs);
    j.stored.resize((size_t) h.rows * h.vecs);
    const int ok = fread(j.w.data(), wrec(h.cols), h.rows, f) == h.rows &&
                   fread(j.a.data(), arec(h.cols), h.vecs, f) == h.vecs &&
                   fread(j.stored.data(), sizeof(float), j.stored.size(), f) == j.stored.size();
    fclose(f);
    return ok;
}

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

/* Field by field, so a wrong SOC_GEMV_CAPS cannot pass by matching itself. */
static void check_regs(uint32_t ver, uint32_t caps, int * ok) {
    if (ver != SOC_V3_VERSION || caps != SOC_GEMV_CAPS || (caps & SOC_ACCEL_CAP_XLATE) != 0 ||
        !(caps & SOC_V3_CAP_ENGINE) || ((caps >> 3) & 3u) != 0 || ((caps & SOC_V3_CAP_KV8) != 0) != (SOC_GEMV_KV8 != 0) || SOC_V3_CAP_DESIGN(caps) != SOC_V3_DESIGN_A16Q4 ||
        SOC_ACCEL_CAP_MAX_VECS(caps) != SOC_V3_MAX_VECS || SOC_ACCEL_CAP_MAX_BLOCKS(caps) != SOC_V3_MAX_BLOCKS) {
        *ok = 0;
    }
}

static void run_job(const char * what, const job_t & j) {
    const uint32_t res_addr = SOC_ACCEL_ROUND_UP(ACT_ADDR + j.vecs * arec(j.cols), 16u) + 0x40;
    const uint32_t stride   = SOC_ACCEL_RESULT_BYTES(j.rows);
    const uint32_t res_len  = (uint32_t) SOC_ACCEL_RESULTS_BYTES(j.rows, j.vecs);
    const uint32_t w_addr   = SOC_ACCEL_ROUND_UP(res_addr + res_len, 16u) + 0x30; /* crosses 4 KB inside bursts */
    const uint64_t end      = (uint64_t) w_addr + (uint64_t) j.rows * wrec(j.cols) + 0x100;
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
    const std::vector<soc_beat_t> before = mem;

    const size_t       rs = SOC_GEMV_RES_STRIDE(j.rows);
    std::vector<float> want(rs * j.vecs);
    soc_gemv_exact_job_act(SOC_FMT_Q4_0, SOC_ACT_A16, j.rows, j.cols, j.vecs, j.w.data(), j.a.data(), want.data());
    uint32_t stored_bad = 0;
    for (size_t k = 0; k < j.stored.size(); k++) {
        stored_bad += memcmp(&j.stored[k], &want[(k / j.rows) * rs + k % j.rows], 4) != 0;
    }

    uint32_t       ver = 0, caps = 0;
    const uint32_t rc  = soc_gemv(mem.data(), j.rows, j.cols, w_addr, ACT_ADDR, res_addr, 0, 0, 0, j.vecs, &ver, &caps, mem.data());
    int            ok  = rc == SOC_ACCEL_OK && stored_bad == 0;
    check_regs(ver, caps, &ok);

    uint32_t bad = 0, first_bad = 0, first_vec = 0, got_bits = 0, want_bits = 0;
    for (uint32_t v = 0; v < j.vecs; v++) {
        for (uint32_t r = 0; r < j.rows; r++) {
            uint32_t got = 0, exp;
            for (int b = 0; b < 4; b++) {
                got |= (uint32_t) get_byte(mem, res_addr + (uint64_t) v * stride + 4ull * r + b) << (8 * b);
            }
            memcpy(&exp, &want[rs * v + r], 4);
            if (got != exp && bad++ == 0) {
                first_bad = r, first_vec = v, got_bits = got, want_bits = exp;
            }
        }
    }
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
    char detail[200];
    snprintf(detail, sizeof(detail),
             "rc %u, %u of %u results differ (first row %u vector %u: 0x%08x, want 0x%08x), %llu stray bytes, %u stored "
             "results off",
             rc, bad, j.rows * j.vecs, first_bad, first_vec, got_bits, want_bits, (unsigned long long) touched,
             stored_bad);
    report(what, j.rows, j.cols, j.vecs, ok, detail);
}

static void run_error(const char * what, uint32_t want, uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w_addr,
                      uint32_t act_addr, uint32_t res_addr, uint32_t flags) {
    std::vector<soc_beat_t> mem(SOC_GEMV_COSIM_BEATS);
    for (size_t i = 0; i < mem.size(); i++) {
        mem[i] = soc_beat_t(i * 0x9E3779B97F4A7C15ull);
    }
    const std::vector<soc_beat_t> before = mem;
    uint32_t                      ver = 0, caps = 0;
    const uint32_t rc = soc_gemv(mem.data(), rows, cols, w_addr, act_addr, res_addr, 0, 0, flags, vecs, &ver, &caps, mem.data());
    const uint32_t chk = (flags & SOC_V3_FLAG_TOKEN) ? soc_v3_check_token(rows, cols, vecs, w_addr, act_addr, res_addr, flags)
                                                    : soc_gemv_check(rows, cols, vecs, w_addr, act_addr, res_addr, flags);
    int ok = rc == want && chk == want;
    check_regs(ver, caps, &ok);
    ok = ok && mem == before;
    char detail[80];
    snprintf(detail, sizeof(detail), "rc %u, want %u", rc, want);
    report(what, rows, cols, vecs, ok, detail);
}

static void errors(void) {
    const uint32_t A = ACT_ADDR, R = 0x2000, W = 0x4000, V = SOC_V3_MAX_VECS;
    const uint32_t WB = wrec(64), AB = arec(64); /* 48 and 144 bytes at 64 columns */
    run_error("probe (rows 0)", SOC_ACCEL_OK, 0, 32, 1, 0, 0, 0, 0);
    run_error("probe, cols not checked", SOC_ACCEL_OK, 0, 0, 1, 0, 0, 0, 0);
    run_error("probe, vecs not checked", SOC_ACCEL_OK, 0, 32, 0, 0, 0, 0, 0);
    run_error("flags: XLATE", SOC_ACCEL_ERR_FLAGS, 4, 64, 1, W, A, R, SOC_ACCEL_FLAG_XLATE);
    run_error("flags: reserved bit", SOC_ACCEL_ERR_FLAGS, 4, 64, 1, W, A, R, 1u << 31);
    run_error("flags before cols", SOC_ACCEL_ERR_FLAGS, 4, 33, 1, W, A, R, 4); /* bit 1 is the token job */
    run_error("cols 0", SOC_ACCEL_ERR_COLS, 4, 0, 1, W, A, R, 0);
    run_error("cols not a multiple of 32", SOC_ACCEL_ERR_COLS, 4, 48, 1, W, A, R, 0);
    run_error("cols above max (768)", SOC_ACCEL_ERR_COLS, 4, SOC_V3_MAX_COLS + 32, 1, W, A, R, 0);
    run_error("cols v2 allows (896)", SOC_ACCEL_ERR_COLS, 4, 896, 1, W, A, R, 0);
    run_error("cols before rows", SOC_ACCEL_ERR_COLS, SOC_V3_MAX_ROWS + 1, 40, 1, W, A, R, 0);
    run_error("rows above max (4,096)", SOC_ACCEL_ERR_ROWS, SOC_V3_MAX_ROWS + 1, 64, 1, W, A, R, 0);
    run_error("rows v2 allows (2^24 - 1)", SOC_ACCEL_ERR_ROWS, SOC_ACCEL_MAX_ROWS, 64, 1, W, A, R, 0);
    run_error("rows before vecs", SOC_ACCEL_ERR_ROWS, SOC_V3_MAX_ROWS + 1, 64, 0, W, A, R, 0);
    run_error("vecs 0", SOC_ACCEL_ERR_VECS, 4, 64, 0, W, A, R, 0);
    run_error("vecs above max (1)", SOC_ACCEL_ERR_VECS, 4, 64, V + 1, W, A, R, 0);
    run_error("vecs v2 allows (8)", SOC_ACCEL_ERR_VECS, 4, 64, SOC_ACCEL_MAX_VECS, W, A, R, 0);
    run_error("vecs before align", SOC_ACCEL_ERR_VECS, 4, 64, 0, W + 8, A, R, 0);
    run_error("w_addr unaligned", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W + 8, A, R, 0);
    run_error("act_addr unaligned", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W, A + 4, R, 0);
    run_error("res_addr unaligned", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W, A, R + 2, 0);
    run_error("align before range", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, RANGE_TOP + 1, A, R, 0);
    run_error("weights pass DDR top", SOC_ACCEL_ERR_RANGE, 4, 64, 1, DDR_TOP - 4 * WB + 16, A, R, 0);
    run_error("activations pass DDR top", SOC_ACCEL_ERR_RANGE, 4, 64, 1, W, DDR_TOP - AB + 16, R, 0);
    run_error("results pass DDR top", SOC_ACCEL_ERR_RANGE, 8, 64, 1, W, A, RANGE_TOP, 0);
    /* Q4_0 and A16 spans, not Q8_0's: buffers that end exactly at DDR_TOP pass, one beat more fails. */
    const int edge_ok = soc_gemv_check(4, 64, 1, DDR_TOP - 4 * WB, A, R, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, 1, DDR_TOP - 4 * WB - 16, A, R, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, V, W, DDR_TOP - V * AB, R, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, V, W, DDR_TOP - V * AB + 16, R, 0) == SOC_ACCEL_ERR_RANGE &&
                        soc_gemv_check(4, 64, V, W, A, DDR_TOP - V * 16, 0) == SOC_ACCEL_OK &&
                        soc_gemv_check(4, 64, V, W, A, DDR_TOP - V * 16 + 16, 0) == SOC_ACCEL_ERR_RANGE;
    report("check: Q4_0/A16 spans at DDR top", 4, 64, V, edge_ok, "");
    run_error("probe has no range", SOC_ACCEL_OK, 0, 64, 1, RANGE_TOP, RANGE_TOP, RANGE_TOP, 0);
    /* The token job's register checks (INTERFACE.md 11.9): ROWS token, COLS position, W image, ACT KV,
     * RES logits; all before any memory access. Its header checks need a model image: tb_engine. */
    const uint32_t TK = SOC_V3_FLAG_TOKEN;
    run_error("token: another flag with it", SOC_ACCEL_ERR_FLAGS, 1, 0, 1, W, A, R, TK | 1u);
    run_error("token: position 512", SOC_ACCEL_ERR_COLS, 1, SOC_V3_CTX, 1, W, A, R, TK);
    run_error("token: position before token", SOC_ACCEL_ERR_COLS, SOC_V3_VOCAB, SOC_V3_CTX, 1, W, A, R, TK);
    run_error("token: token 4096", SOC_ACCEL_ERR_ROWS, SOC_V3_VOCAB, 0, 1, W, A, R, TK);
    run_error("token: vecs 2", SOC_ACCEL_ERR_VECS, 1, 0, 2, W, A, R, TK);
    run_error("token: vecs 0", SOC_ACCEL_ERR_VECS, 1, 0, 0, W, A, R, TK);
    run_error("token: model image unaligned", SOC_ACCEL_ERR_ALIGN, 1, 0, 1, W + 8, A, R, TK);
    run_error("token: logits unaligned", SOC_ACCEL_ERR_ALIGN, 1, 0, 1, W, A, R + 4, TK);
    run_error("token: KV cache past DDR top", SOC_ACCEL_ERR_RANGE, 1, 0, 1, W, DDR_TOP - 0x1000, R, TK);
    run_error("token: logits past DDR top", SOC_ACCEL_ERR_RANGE, 1, 0, 1, W, A, DDR_TOP - 0x100, TK);
}

static void edge_cases(void) {
    for (uint32_t i = 0; i < N_EDGE_EXPS; i++) {
        job_t j;
        edge_job(j, i, 1);
        run_job("edge: scales x exponents x extremes", j);
    }
    /* Every FP16 subnormal and zero, both signs, as a weight scale, against exponent 0. */
    job_t j;
    job_init(j, 2048, 32, 1);
    for (uint32_t r = 0; r < j.rows; r++) {
        uint8_t * rec = &j.w[(size_t) r * wrec(32)];
        put_scale(rec, 0, (uint16_t) (((r & 1024) << 5) | (r & 1023)));
        for (uint32_t c = 0; c < 32; c++) {
            put_wval(rec, 32, c, 1 + (int) (c % 3));
        }
    }
    for (uint32_t c = 0; c < 32; c++) {
        put_aval(&j.a[0], 32, c, -1 - (int) (c % 5) * 7000);
    }
    run_job("edge: every subnormal weight scale", j);
    /* The accumulator bound: every block -8 x -32768 at the largest scale and exponent, all 24 blocks. */
    job_init(j, 3, SOC_V3_MAX_COLS, 1);
    for (uint32_t r = 0; r < 3; r++) {
        uint8_t * rec = &j.w[(size_t) r * wrec(SOC_V3_MAX_COLS)];
        for (uint32_t b = 0; b < SOC_V3_MAX_BLOCKS; b++) {
            put_scale(rec, b, r == 0 ? 0x7bff : r == 1 ? 0xfbff : 0x0001);
        }
    }
    for (uint32_t b = 0; b < SOC_V3_MAX_BLOCKS; b++) {
        j.a[b] = (uint8_t) (int8_t) SOC_A16_EXP_MAX;
    }
    for (uint32_t c = 0; c < SOC_V3_MAX_COLS; c++) {
        put_aval(&j.a[0], SOC_V3_MAX_COLS, c, -32768);
    }
    run_job("edge: accumulator bound", j); /* weights all nibble 0 = -8 (job_init zero-fills) */
    /* Exact cancellation: block 1 cancels block 0; the result is the tiny block 2, or +0. */
    for (int n = 0; n < 2; n++) {
        random_job(j, 4, 96, 1, 1);
        for (uint32_t r = 0; r < 4; r++) {
            uint8_t * rec = &j.w[(size_t) r * wrec(96)];
            memcpy(rec + 2, rec, 2);
            memcpy(rec + SOC_ACCEL_SCALE_BYTES(96) + 16, rec + SOC_ACCEL_SCALE_BYTES(96), 16);
            put_scale(rec, 2, n ? 0x0001 : 0x0000);
        }
        for (uint32_t v = 0; v < 1; v++) {
            uint8_t * rec = &j.a[(size_t) v * arec(96)];
            rec[1]        = rec[0];
            for (uint32_t k = 0; k < 32; k++) {
                const uint8_t * p = rec + SOC_A16_EXP_BYTES(96) + 2 * k;
                int             x = (int16_t) (uint16_t) (p[0] | (p[1] << 8));
                x                 = x == -32768 ? -32767 : x;
                put_aval(rec, 96, k, x);
                put_aval(rec, 96, 32 + k, -x);
            }
        }
        run_job(n ? "edge: cancellation, tiny rest" : "edge: exact cancellation to +0", j);
    }
    /* Out-of-domain: an Inf weight scale in one row gives NaN there only; an exponent outside -32 .. 8 gives
     * NaN in every row. */
    random_job(j, 5, 288, 1, 1);
    put_scale(&j.w[(size_t) 2 * wrec(288)], 7, 0x7c00);
    run_job("edge: Inf weight scale", j);
    j.a[4] = (uint8_t) (int8_t) (SOC_A16_EXP_MAX + 1);
    run_job("edge: activation exponent out of range", j);
}

/* Co-simulation bisection: the subnormal sweep's first rows, then one change at a time. */
static void debug_set(void) {
    for (int variant = 0; variant < 6; variant++) {
        job_t j;
        job_init(j, 8, 32, 1);
        for (uint32_t r = 0; r < j.rows; r++) {
            uint8_t * rec = &j.w[(size_t) r * wrec(32)];
            put_scale(rec, 0, variant == 1 ? rnd_scale() : variant == 4 ? (uint16_t) (0x0400 + r) : variant == 5 ? (uint16_t) (0x0800 + r) : (uint16_t) r);
            for (uint32_t c = 0; c < 32; c++) {
                put_wval(rec, 32, c, variant == 2 ? (int) (rnd() % 16) - 8 : 1 + (int) (c % 3));
            }
        }
        j.a[0] = (uint8_t) (int8_t) (variant == 3 ? -12 : 0);
        for (uint32_t c = 0; c < 32; c++) {
            put_aval(&j.a[0], 32, c, -1 - (int) (c % 5) * 7000);
        }
        static const char * const names[] = { "debug: subnormal rows", "debug: normal scales", "debug: random weights",
                                              "debug: exponent -12", "debug: smallest normal (e 0)", "debug: exponent field 2 (e 1)" };
        run_job(names[variant], j);
    }
}

/* Rounding sweep: the accumulator's leading bit through every position the FP32 rounding handles. One
 * job per activation exponent (-32 .. 8); rows take every weight-scale exponent field 0 .. 30 (0:
 * subnormal), both signs, with mantissas 0x001, 0x200 and 0x3ff, and one-block dot products from 1
 * (weight 1 against a single 1) to 2^23 (all -8 x -32768), including values whose rounding is a tie.
 * Row 0 and every 10th row have scale +-0: an exact zero sum followed by nonzero rows, which an NVEC = 1
 * build once got wrong in RTL (every row after a zero row read 0). A fourth job puts Inf-scale (NaN)
 * rows between ordinary ones. */
static void round_sweep(void) {
    for (int e = SOC_A16_EXP_MIN; e <= SOC_A16_EXP_MAX; e++) {
        static const uint16_t mans[] = { 0x001, 0x200, 0x3ff };
        static const struct {
            int w, a, n; /* n elements of weight w x activation a, the rest 0 */
        } dots[] = { { 1, 1, 1 }, { 3, 21845, 1 }, { 7, 32767, 32 }, { -8, -32768, 32 }, { 5, 16385, 17 }, { -1, 1, 1 } };
        const uint32_t nd = sizeof(dots) / sizeof(dots[0]), rows = 31 * 3 * 2 * nd;
        job_t          j;
        job_init(j, rows, 32, 1);
        uint32_t r = 0;
        for (uint32_t x = 0; x <= 30; x++) {
            for (uint32_t m = 0; m < 3; m++) {
                for (uint32_t sgn = 0; sgn < 2; sgn++) {
                    for (uint32_t d = 0; d < nd; d++, r++) {
                        uint8_t * rec = &j.w[(size_t) r * wrec(32)];
                        /* row 0 and every 10th row: scale 0, so an exact zero sum, then nonzero rows after it */
                        const uint16_t d16 = r % 10 == 0 ? (uint16_t) (sgn << 15) : (uint16_t) ((sgn << 15) | (x << 10) | mans[m]);
                        put_scale(rec, 0, d16);
                        for (uint32_t c = 0; c < 32; c++) {
                            put_wval(rec, 32, c, (int) c < dots[d].n ? dots[d].w : 0);
                        }
                    }
                }
            }
        }
        /* One activation for every row: the dot pattern needs the activation per element, so row d of each
         * group uses the first n elements; the activation is a, everywhere. Weights carry the pattern. */
        j.a[0] = (uint8_t) (int8_t) e;
        for (uint32_t c = 0; c < 32; c++) {
            put_aval(&j.a[0], 32, c, dots[0].a);
        }
        run_job("round sweep, activation 1", j);
        for (uint32_t c = 0; c < 32; c++) {
            put_aval(&j.a[0], 32, c, (c & 1) ? -32768 : 32767);
        }
        run_job("round sweep, activation +-max", j);
        for (uint32_t c = 0; c < 32; c++) {
            put_aval(&j.a[0], 32, c, 21845 + (int) c * 331);
        }
        run_job("round sweep, activation mixed", j);
        /* NaN rows followed by ordinary ones: an Inf scale at row 3 and every 10th row after it */
        for (uint32_t k = 3; k < j.rows; k += 10) {
            put_scale(&j.w[(size_t) k * wrec(32)], 0, 0x7c00);
        }
        run_job("round sweep, NaN rows between", j);
    }
}

/* The engine's GEMV path (C simulation only until the engine is wired to the top): the hooks with X32
 * results, into the on-chip array and to DDR, against soc_eng_x32_from_sum of the exact sum. */
static void engine_hooks(void) {
    static const uint32_t shapes[][2] = { { 288, 288 }, { 768, 288 }, { 288, 768 }, { 37, 288 }, { 4096, 288 }, { 1, 32 } };
    for (const auto & sh : shapes) {
        for (int to_ddr = 0; to_ddr < 2; to_ddr++) {
            const uint32_t rows = sh[0], cols = sh[1];
            if (!to_ddr && rows > SOC_V3_DIM) {
                continue; /* the engine's t32 vector holds SOC_V3_DIM */
            }
            job_t j;
            random_job(j, rows, cols, 1, 1);
            ap_int<8>  ex[SOC_V3_MAX_BLOCKS];
            ap_int<16> va[SOC_V3_MAX_COLS];
            for (uint32_t b = 0; b < cols / 32; b++) {
                ex[b] = (int8_t) j.a[b];
            }
            for (uint32_t c = 0; c < cols; c++) {
                const uint8_t * p = &j.a[SOC_A16_EXP_BYTES(cols) + 2 * c];
                va[c]             = (int16_t) (uint16_t) (p[0] | (p[1] << 8));
            }
            const uint32_t          w_addr = 0x1000, res_addr = 0x10;
            const size_t            beats  = (w_addr + (size_t) rows * wrec(cols) + 15) / 16 + 64;
            std::vector<soc_beat_t> mem(beats > SOC_GEMV_COSIM_BEATS ? beats : SOC_GEMV_COSIM_BEATS);
            put_bytes(mem, w_addr, j.w.data(), j.w.size());
            /* #125: the weights through a FIFO, as the engine's weight reader streams them */
            hls::stream<soc_beat_t> wq;
            for (uint32_t i = 0; i < rows * wrec(cols) / 16; i++) {
                wq.write(mem[w_addr / 16 + i]);
            }
            core_set_act(cols, ex, va);
            core_gemv(mem.data(), wq, rows, cols, to_ddr, res_addr, SOC_SINK_T32, true);
            uint32_t bad = 0;
            for (uint32_t r = 0; r < rows; r++) {
                int           nan;
                const int32_t want = soc_eng_x32_from_sum(
                    soc_gemv_row_sum_a16(SOC_FMT_Q4_0, cols, &j.w[(size_t) r * wrec(cols)], j.a.data(), &nan));
                uint32_t got = 0;
                if (to_ddr) {
                    for (int b = 0; b < 4; b++) {
                        got |= (uint32_t) get_byte(mem, res_addr + 4ull * r + b) << (8 * b);
                    }
                } else {
                    got = engine_t32_at(r);
                }
                bad += got != (uint32_t) (nan ? 0 : want);
            }
            char detail[96];
            snprintf(detail, sizeof(detail), "%u of %u X32 results differ", bad, rows);
            report(to_ddr ? "engine hook: X32 to DDR" : "engine hook: X32 to the array", rows, cols, 1, bad == 0, detail);
        }
    }
}

int main(int argc, char ** argv) {
    static const struct {
        const char * name;
        uint32_t     perf_cols;
        uint32_t     perf_vecs;
    } modes[] = { { "quick", 0, 0 }, { "perf288", 288, 1 }, { "perf768", 768, 1 }, { "debug", 0, 0 }, { "sweep", 0, 0 } };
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
    printf("soc_gemv A16Q4 testbench: mode %s, SOC_V3_MAX_COLS %u, SOC_V3_MAX_ROWS %u, SOC_V3_MAX_VECS %u\n", mode,
           SOC_V3_MAX_COLS, SOC_V3_MAX_ROWS, SOC_V3_MAX_VECS);
    job_t j;
    if (!strcmp(mode, "debug")) {
        debug_set();
    } else if (!strcmp(mode, "sweep")) {
        round_sweep();
    } else if (perf_cols != 0) {
        random_job(j, 64, perf_cols, perf_vecs, 0);
        run_job("perf", j);
    } else if (!strcmp(mode, "quick")) {
        engine_hooks();
        static const uint32_t shapes[][2] = {
            { 5, 32 }, { 3, 64 }, { 7, 288 }, { 4, 768 }, { 1, 288 }, { 9, 736 }, { 4096, 32 },
        };
        for (const auto & s : shapes) {
            random_job(j, s[0], s[1], 1, 1);
            run_job("random, scaled down", j);
        }
        edge_cases();
        errors();
    } else {
        /* accel-lm-5M and tiny-lm-8M: q/k/v/o 288x288, q+k+v 864x288, gate/up 768x288, gate+up 1536x288,
         * down 288x768, output 4096x288; then other widths. */
        static const uint32_t shapes[][2] = {
            { 288, 288 }, { 864, 288 }, { 768, 288 }, { 1536, 288 }, { 288, 768 }, { 4096, 288 }, { 4096, 768 },
            { 64, 64 },   { 1, 32 },    { 2, 32 },    { 3, 96 },     { 7, 224 },   { 37, 288 },   { 1, 768 },
        };
        for (const auto & s : shapes) {
            random_job(j, s[0], s[1], 1, 0);
            run_job("random", j);
            random_job(j, s[0], s[1], 1, 1);
            run_job("random, full int16 range", j);
        }
        edge_cases();
        errors();
        engine_hooks();
    }
    for (int i = first_file; i < argc; i++) {
        if (!load_vectors(j, argv[i])) {
            printf("FAIL cannot read %s (or not Q4_0 x A16 within the v3 limits)\n", argv[i]);
            g_fail++;
            continue;
        }
        const char * base = strrchr(argv[i], '/');
        /* one job per vector (SOC_V3_MAX_VECS is 1), each against its own stored results */
        for (uint32_t v = 0; v < j.vecs; v++) {
            job_t one;
            job_init(one, j.rows, j.cols, 1);
            one.w = j.w;
            memcpy(one.a.data(), &j.a[(size_t) v * arec(j.cols)], arec(j.cols));
            one.stored.assign(j.stored.begin() + (size_t) v * j.rows, j.stored.begin() + (size_t) (v + 1) * j.rows);
            char name[160];
            snprintf(name, sizeof(name), "%s v%u", base ? base + 1 : argv[i], v);
            run_job(name, one);
        }
    }
    printf("%d jobs, %d failed\n%s\n", g_jobs, g_fail, g_fail ? "RESULT: FAIL" : "RESULT: PASS");
    return g_fail ? 1 : 0;
}
