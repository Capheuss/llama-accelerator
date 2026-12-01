/* Standalone accelerator test against the golden model (#18). No llama.cpp: hardware and interface
 * faults show up here apart from HAL faults.
 *
 *   accel_test [--core v2|A16Q8|A16Q4] [--quick] [--repeat N] [--vectors DIR] [--seed S] [--cached]
 *
 * Runs jobs through the device layer (accel_dev.h: the board through /dev/soc_accel, or a host stub)
 * and compares every result bit for bit with the core's reference (accel_core.h). --core v2 (default):
 * Q8_0 x Q8_0 against soc_gemv_hw_job() (soc/golden), which INTERFACE.md section 8 makes the reference
 * for v1/v2's summation order. The v3 designs (#81, soc/golden/soc_accel_v3.h) are exact: A16Q8 (Q8_0 x
 * A16) and A16Q4 (Q4_0 x A16) against soc_gemv_exact_job_act(), the correctly rounded exact dot product,
 * whatever the core's accumulator structure. Cases:
 *   - probe job: HW_VERSION and every HW_CAPS field (v3: version 2.0 and the design code)
 *   - every matrix shape of the baseline (Qwen2.5-0.5B), model M (MNN-Pocket-0.3B) and TinyStories,
 *     at full row count (--quick scales vocabulary-sized ones down), with 1 and with the most vectors
 *     the job size rule (soc_accel_job_fits) allows; model M's also at every count in between (run last)
 *   - every vector count, rows not a multiple of 4, 32 and 5,120 columns, int8 -128
 *   - Lab 2 edge cases: extreme and subnormal scale pairs against extreme values; every FP16 subnormal
 *   - accel-lm-5M / tiny-lm-8M shapes, with q/k/v and gate/up stacked as #81's engine runs them
 *   - real-model rows from soc/golden/dump_vectors.py files (SOCGEMV1, Q8_0 x Q8_0) and #104's
 *     capture_vectors files (SOCGEMV2: whole matrices, up to 8 vectors) (--vectors). Files whose formats
 *     are not the core's are skipped. For exact cores the file's stored exact results must also equal
 *     the recomputed reference
 *   - every error code and the order between them; the next job after each error must pass
 *   - back-to-back random jobs
 * Each result is checked; so is every byte the job must not write: the activations, 64 guard bytes
 * after the result arrays, and the first and last weight beats. Wall time per job is measured from the
 * write of AP_START to AP_CTRL reading finished (the IP has no cycle counter); with --repeat N each job
 * runs N times and the fastest is reported. Exit status: 0 if every check passed.
 * Activations go in the I/O buffer (non-cacheable) and results in their own buffer, as the HAL places
 * them. Every job, error jobs included, follows INTERFACE.md 6.3's cache protocol: DC CIVAC over the
 * result area after finishing, as the HAL does, and also before AP_START, because this test (unlike the
 * HAL) writes guard bytes there. --cached maps the result buffer write-back cacheable (#77), as the HAL
 * does, so a missed or misplaced invalidate shows up as wrong results; without it the buffer is
 * non-cacheable and the maintenance does nothing. */
#define _GNU_SOURCE
#include <dirent.h>
#include <inttypes.h>
#if defined(__linux__)
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "accel_core.h"
#include "model_gguf.h"
#include "accel_dev.h"
#include "gemv_exact.h"
#include "gemv_q8_0.h"
#include "soc_accel_regs.h"

#define GUARD       0xA5u
#define GUARD_BYTES 64u
#define IO_ALLOC    (SOC_ACCEL_IO_BYTES + 4096u)
#define W_ALLOC_MAX (160u << 20) /* the baseline's output matrix is 145.9 MB of records */
#define W_ALLOC_MIN (8u << 20)

static accel_buf wbuf, iobuf, resbuf;
static uint64_t  g_timeout_ns; /* nonzero: this job's timeout (the token job's) */
static uint32_t  g_tok_repeat; /* --repeat-token R: each token job run R more times, back to back */
static uint32_t  g_settle_us;  /* --settle-us U: sleep U us before each token's first timed job */
/* --cpu-load MODE (#119): what the CPU does while a token job runs, until it finishes (AP_CTRL read about every 10 us):
 * idle (only those reads), alu (arithmetic in registers), l1 (read-modify-write over 16 KB: L1, no DDR), ddr-rd
 * (sequential reads over 16 MB: far beyond the 1 MB L2), ddr-rw (read-modify-write over 16 MB). Unset: spin on AP_CTRL. */
enum { LOAD_SPIN, LOAD_IDLE, LOAD_ALU, LOAD_L1, LOAD_DDR_RD, LOAD_DDR_RW };
static int       g_load = LOAD_SPIN;
static uint64_t * g_load_buf;
static uint64_t  g_load_work; /* bytes or iterations done under load, summed (keeps the loops observable) */

/* --hp1-rdqos N (#119): S_AXI_HP1_FPD's read QoS (AFIFM3 RDQOS, 0xFD390008, 4 bits; boot value 3, which DDRC port 4 maps to
 * the low-priority read queue; above 3 maps to the video-priority queue, as HP0's 7). Set for the run through /dev/mem,
 * read back, restored at exit and on SIGINT/SIGTERM. */
#define HP1_AFIFM_BASE 0xFD390000u
#define AFIFM_RDQOS    0x08u
static volatile uint32_t * g_hp1;
static uint32_t            g_hp1_saved;
static void hp1_restore(void) {
    if (g_hp1) {
        g_hp1[AFIFM_RDQOS / 4] = g_hp1_saved;
        printf("hp1-rdqos: restored RDQOS to %u (reads back %u)\n", g_hp1_saved, g_hp1[AFIFM_RDQOS / 4] & 0xF);
        fflush(stdout);
        g_hp1 = NULL;
    }
}
#if defined(__linux__)
static void hp1_on_signal(int sig) {
    hp1_restore();
    signal(sig, SIG_DFL);
    raise(sig);
}
#endif
static int hp1_set(uint32_t q) {
#if defined(__linux__)
    const int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) { perror("hp1-rdqos: open /dev/mem (root)"); return -1; }
    void * p = mmap(NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t) HP1_AFIFM_BASE);
    close(fd);
    if (p == MAP_FAILED) { perror("hp1-rdqos: mmap"); return -1; }
    g_hp1       = (volatile uint32_t *) p;
    g_hp1_saved = g_hp1[AFIFM_RDQOS / 4];
    atexit(hp1_restore);
    signal(SIGINT, hp1_on_signal);
    signal(SIGTERM, hp1_on_signal);
    g_hp1[AFIFM_RDQOS / 4] = q & 0xFu;
    const uint32_t got = g_hp1[AFIFM_RDQOS / 4];
    printf("hp1-rdqos: RDQOS was %u, set to %u, reads back %u\n", g_hp1_saved & 0xF, q & 0xF, got & 0xF);
    return (got & 0xF) == (q & 0xF) ? 0 : -1;
#else
    (void) q;
    fprintf(stderr, "hp1-rdqos: Linux only\n");
    return -1;
#endif
}
static const accel_core * g_core;
static uint32_t           g_caps; /* the probe's HW_CAPS (#125: KV8 picks the engine test's KV records) */
static int       g_cached;
static int       g_jobs, g_fail, g_skip, g_repeat = 1, g_quick;
static uint64_t  g_rng = 0x9E3779B97F4A7C15ull;

static uint32_t rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}

/* Random normal FP16 scale, like ggml's: either sign, exponent 2^-14 .. 2^-1. */
static uint16_t rnd_scale(void) {
    return (uint16_t) (((rnd() & 1) << 15) | ((1 + rnd() % 14) << 10) | (rnd() & 0x3ff));
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

typedef struct {
    uint32_t  rows, cols, vecs;
    uint8_t * w;      /* rows weight records of the core's format */
    uint8_t * a;      /* vecs activation records of the core's format */
    float *   stored; /* SOCGEMV2 files: the file's exact results (vector-major, rows each), or NULL */
} job_t;

static size_t wrec(uint32_t cols) {
    return soc_weight_record_bytes(g_core->wfmt, cols);
}

static size_t arec(uint32_t cols) {
    return soc_act_record_bytes(g_core->act, cols);
}

static void job_alloc(job_t * j, uint32_t rows, uint32_t cols, uint32_t vecs) {
    j->rows   = rows;
    j->cols   = cols;
    j->vecs   = vecs;
    j->w      = calloc((size_t) rows, wrec(cols));
    j->a      = calloc(vecs, arec(cols));
    j->stored = NULL;
    if (!j->w || !j->a) {
        fprintf(stderr, "out of memory for a %u x %u job\n", rows, cols);
        exit(2);
    }
}

static void job_free(job_t * j) {
    free(j->w);
    free(j->a);
    free(j->stored);
    j->w = j->a = NULL;
    j->stored   = NULL;
}

static void put_scale(uint8_t * rec, uint32_t b, uint16_t d) {
    rec[2 * b]     = (uint8_t) d;
    rec[2 * b + 1] = (uint8_t) (d >> 8);
}

/* Weight value i of a record: int8 for Q8_0; for Q4_0 (-8 .. 7) the nibble of ggml's order. */
static void put_wval(uint8_t * rec, uint32_t cols, uint32_t i, int v) {
    const uint32_t sb = SOC_ACCEL_SCALE_BYTES(cols);
    if (g_core->wfmt == SOC_FMT_Q8_0) {
        rec[sb + i] = (uint8_t) (int8_t) v;
        return;
    }
    const uint32_t b = i / 32, k = i % 32;
    uint8_t *      byte = rec + sb + 16 * b + k % 16;
    const uint8_t  n    = (uint8_t) ((v + 8) & 0xf);
    *byte = k < 16 ? (uint8_t) ((*byte & 0xf0) | n) : (uint8_t) ((*byte & 0x0f) | (n << 4));
}

/* Activation value i: int8 for Q8_0, int16 for A16. */
static void put_aval(uint8_t * rec, uint32_t cols, uint32_t i, int v) {
    if (g_core->act == SOC_ACT_Q8_0) {
        rec[SOC_ACCEL_SCALE_BYTES(cols) + i] = (uint8_t) (int8_t) v;
        return;
    }
    const uint16_t u = (uint16_t) (int16_t) v;
    rec[SOC_A16_EXP_BYTES(cols) + 2 * i]     = (uint8_t) u;
    rec[SOC_A16_EXP_BYTES(cols) + 2 * i + 1] = (uint8_t) (u >> 8);
}

/* Activation block scale: an FP16 for Q8_0, the exponent for A16. */
static void put_ascale(uint8_t * rec, uint32_t b, int code) {
    if (g_core->act == SOC_ACT_Q8_0) {
        put_scale(rec, b, (uint16_t) code);
    } else {
        rec[b] = (uint8_t) (int8_t) code;
    }
}

/* Random A16 exponent: mostly a norm output's (about 2^-14 .. 2^-9 per LSB), else anywhere in range. */
static int rnd_exp(void) {
    return (rnd() % 4) ? -14 + (int) (rnd() % 6)
                       : SOC_A16_EXP_MIN + (int) (rnd() % (uint32_t) (SOC_A16_EXP_MAX - SOC_A16_EXP_MIN + 1));
}

/* vmin .. vmax are int8 bounds; Q4_0 weights take their whole range, A16 values the int16 range (-32768
 * only where vmin is -128). */
static void random_job(job_t * j, uint32_t rows, uint32_t cols, uint32_t vecs, int vmin, int vmax) {
    const size_t   wb = wrec(cols), ab = arec(cols);
    const uint32_t nb = cols / 32;
    job_alloc(j, rows, cols, vecs);
    for (uint32_t r = 0; r < rows; r++) {
        uint8_t * rec = j->w + (size_t) r * wb;
        for (uint32_t b = 0; b < nb; b++) {
            put_scale(rec, b, rnd_scale());
        }
        for (uint32_t c = 0; c < cols; c++) {
            put_wval(rec, cols, c,
                     g_core->wfmt == SOC_FMT_Q8_0 ? vmin + (int) (rnd() % (uint32_t) (vmax - vmin + 1)) : (int) (rnd() % 16) - 8);
        }
    }
    for (uint32_t v = 0; v < vecs; v++) {
        uint8_t * rec = j->a + (size_t) v * ab;
        for (uint32_t b = 0; b < nb; b++) {
            put_ascale(rec, b, g_core->act == SOC_ACT_Q8_0 ? rnd_scale() : rnd_exp());
        }
        for (uint32_t c = 0; c < cols; c++) {
            const int lo = g_core->act == SOC_ACT_Q8_0 ? vmin : vmin == -128 ? -32768 : -32767;
            const int hi = g_core->act == SOC_ACT_Q8_0 ? vmax : 32767;
            put_aval(rec, cols, c, lo + (int) (rnd() % (uint32_t) (hi - lo + 1)));
        }
    }
}

static const char * err_name(uint32_t e) {
    static const char * const n[] = { "OK", "ERR_FLAGS", "ERR_COLS", "ERR_ROWS", "ERR_ALIGN", "ERR_RANGE", "ERR_VECS" };
    return e < sizeof(n) / sizeof(n[0]) ? n[e] : "unknown";
}

/* Starts a job and waits for it. Returns AP_RETURN, or -1 on a timeout (the IP is then still busy and
 * nothing more can run). *us is the wall time from AP_START to finished. */
static int64_t start_and_wait(uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w, uint32_t act,
                              uint32_t res, uint32_t flags, double * us) {
    if (!SOC_ACCEL_JOB_FINISHED(accel_rd(SOC_ACCEL_AP_CTRL))) {
        printf("FAIL the IP is not idle before a job\n");
        return -1;
    }
    accel_wr(SOC_ACCEL_ROWS, rows);
    accel_wr(SOC_ACCEL_COLS, cols);
    accel_wr(SOC_ACCEL_W_ADDR, w);
    accel_wr(SOC_ACCEL_ACT_ADDR, act);
    accel_wr(SOC_ACCEL_RES_ADDR, res);
    accel_wr(SOC_ACCEL_CT_ADDR, 0);
    accel_wr(SOC_ACCEL_CT_LEN, 0);
    accel_wr(SOC_ACCEL_FLAGS, flags);
    accel_wr(SOC_ACCEL_VECS, vecs);
    accel_mb();
    /* Jobs the IP refuses still get a timeout: they end in a few cycles. */
    const uint32_t tv      = vecs >= 1 && vecs <= core_max_vecs(g_core) ? vecs : 1;
    const uint32_t tr      = rows <= core_max_rows(g_core) ? rows : 0;
    const uint32_t tc      = cols <= core_max_cols(g_core) ? cols : 0;
    const double   timeout = (g_timeout_ns ? g_timeout_ns : core_timeout_ns(g_core, tr, tc, tv)) / 1e3;
    const double   t0      = now_us();
    accel_wr(SOC_ACCEL_AP_CTRL, SOC_ACCEL_AP_START);
    if (g_load != LOAD_SPIN && (flags & SOC_V3_FLAG_TOKEN)) {
        /* #119: the load runs in slices of about 10 us, AP_CTRL read between slices */
        const size_t n_l1 = 16384 / 8, n_ddr = (16u << 20) / 8;
        size_t       k    = 0;
        uint64_t     acc  = 1;
        for (;;) {
            const double ts = now_us();
            while (now_us() - ts < 10.0) {
                switch (g_load) {
                    case LOAD_ALU:
                        for (int r = 0; r < 64; r++) { acc = acc * 6364136223846793005ull + 1442695040888963407ull; }
                        g_load_work += 64;
                        break;
                    case LOAD_L1:
                        for (int r = 0; r < 64; r++, k = (k + 1) % n_l1) { g_load_buf[k] += acc; }
                        g_load_work += 64 * 8;
                        break;
                    case LOAD_DDR_RD:
                        for (int r = 0; r < 64; r++, k = (k + 8) % n_ddr) { acc += g_load_buf[k]; } /* one 64-byte line each */
                        g_load_work += 64 * 64;
                        break;
                    case LOAD_DDR_RW:
                        for (int r = 0; r < 64; r++, k = (k + 8) % n_ddr) { g_load_buf[k] += acc; }
                        g_load_work += 64 * 64;
                        break;
                    default: break;
                }
            }
            const uint32_t ctrl = accel_rd(SOC_ACCEL_AP_CTRL);
            const double   t    = now_us();
            if (SOC_ACCEL_JOB_FINISHED(ctrl)) {
                *us = t - t0;
                g_load_work += acc & 1;
                accel_mb();
                return accel_rd(SOC_ACCEL_AP_RETURN);
            }
            if (t - t0 > timeout) {
                printf("FAIL timeout after %.0f us (limit %.0f us), AP_CTRL 0x%x: the IP is stuck; stopping\n", t - t0, timeout, ctrl);
                return -1;
            }
        }
    }
    for (;;) {
        const uint32_t ctrl = accel_rd(SOC_ACCEL_AP_CTRL);
        const double   t    = now_us();
        if (SOC_ACCEL_JOB_FINISHED(ctrl)) {
            *us = t - t0;
            break;
        }
        if (t - t0 > timeout) {
            printf("FAIL timeout after %.0f us (limit %.0f us), AP_CTRL 0x%x: the IP is stuck; stopping\n", t - t0,
                   timeout, ctrl);
            return -1;
        }
    }
    accel_mb();
    return accel_rd(SOC_ACCEL_AP_RETURN);
}

static void finish_or_die(int64_t r) {
    if (r < 0) {
        printf("%d jobs, %d failed, %d skipped\nRESULT: FAIL (timeout)\n", g_jobs, g_fail + 1, g_skip);
        exit(1);
    }
}

static void report(int ok, const char * what, const job_t * j, double us, const char * detail) {
    g_jobs++;
    g_fail += !ok;
    const double span = (double) core_span(g_core, j->rows, j->cols);
    printf("%-4s %-38s rows %6u cols %4u vecs %u  %10.1f us  %6.3f GB/s  %s\n", ok ? "ok" : "FAIL", what, j->rows,
           j->cols, j->vecs, us, us > 0 && j->w ? span / us / 1e3 : 0.0, detail);
    fflush(stdout);
}

/* Runs one job and checks it. Weights go at a random 16-byte aligned offset in the weight buffer,
 * activations at the start of the I/O buffer and the result arrays at the start of the result buffer
 * (INTERFACE.md 4.2). */
static void run_job(const char * what, const job_t * j) {
    const uint64_t span = core_span(g_core, j->rows, j->cols);
    const size_t   abytes = (size_t) core_act_bytes(g_core, j->cols, j->vecs);
    const size_t   rbytes = (size_t) SOC_ACCEL_RESULTS_BYTES(j->rows, j->vecs);
    if (span > wbuf.size || abytes > iobuf.size || rbytes + GUARD_BYTES > resbuf.size ||
        !core_job_fits(g_core, j->rows, j->cols, j->vecs)) {
        g_skip++;
        printf("skip %-38s rows %6u cols %4u vecs %u  (%s)\n", what, j->rows, j->cols, j->vecs,
               span > wbuf.size ? "weight buffer too small" : "outside the job size rule");
        return;
    }
    const size_t woff = (size_t) ((rnd() % ((wbuf.size - span) / 16 + 1)) * 16);
    memcpy(wbuf.cpu + woff, j->w, span);
    memcpy(iobuf.cpu, j->a, abytes);

    float * want = malloc(rbytes);
    uint8_t * got = malloc(rbytes + GUARD_BYTES);
    if (!want || !got) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    memset(want, 0, rbytes);
    if (core_exact(g_core)) {
        soc_gemv_exact_job_act(g_core->wfmt, g_core->act, j->rows, j->cols, j->vecs, j->w, j->a, want);
    } else {
        soc_gemv_hw_job(j->rows, j->cols, j->vecs, j->w, j->a, want);
    }

    double best = 0;
    char   detail[160] = "";
    int    ok = 1;
    if (j->stored) { /* the file's exact results must be the reference's, or the file or the model is wrong */
        uint32_t bad = 0;
        for (uint32_t v = 0; v < j->vecs; v++) {
            for (uint32_t r = 0; r < j->rows; r++) {
                bad += memcmp(&j->stored[(size_t) v * j->rows + r], &want[(size_t) SOC_GEMV_RES_STRIDE(j->rows) * v + r], 4) != 0;
            }
        }
        if (bad) {
            snprintf(detail, sizeof(detail), "%u stored exact results differ from soc_gemv_exact_job_act; not run", bad);
            report(0, what, j, 0, detail);
            free(want);
            free(got);
            return;
        }
    }
    for (int rep = 0; rep < g_repeat && ok; rep++) {
        memset(resbuf.cpu, GUARD, rbytes + GUARD_BYTES);
        soc_accel_civac(resbuf.cpu, rbytes + GUARD_BYTES); /* the guard writes must not land after the job */
        double  us;
        int64_t ret = start_and_wait(j->rows, j->cols, j->vecs, wbuf.bus + (uint32_t) woff, iobuf.bus, resbuf.bus,
                                     0, &us);
        finish_or_die(ret);
        best = rep == 0 || us < best ? us : best;
        if (ret != SOC_ACCEL_OK) {
            snprintf(detail, sizeof(detail), "AP_RETURN %" PRId64 " (%s)", ret, err_name((uint32_t) ret));
            ok = 0;
            break;
        }
        soc_accel_civac(resbuf.cpu, rbytes + GUARD_BYTES);
        memcpy(got, resbuf.cpu, rbytes + GUARD_BYTES);
        uint32_t bad = 0, first_v = 0, first_r = 0;
        float    gv = 0, wv = 0;
        for (uint32_t v = 0; v < j->vecs; v++) {
            for (uint32_t r = 0; r < j->rows; r++) {
                const size_t i = (size_t) SOC_GEMV_RES_STRIDE(j->rows) * v + r;
                if (memcmp(got + 4 * i, &want[i], 4) != 0) {
                    if (bad++ == 0) {
                        first_v = v;
                        first_r = r;
                        memcpy(&gv, got + 4 * i, 4);
                        wv = want[i];
                    }
                }
            }
        }
        int guard_ok = 1;
        for (uint32_t k = 0; k < GUARD_BYTES; k++) {
            guard_ok &= got[rbytes + k] == GUARD;
        }
        const int act_ok = memcmp(iobuf.cpu, j->a, abytes) == 0;
        const size_t edge = span < 16 ? (size_t) span : 16;
        const int w_ok = memcmp(wbuf.cpu + woff, j->w, edge) == 0 &&
                         memcmp(wbuf.cpu + woff + span - edge, j->w + span - edge, edge) == 0;
        if (bad) {
            snprintf(detail, sizeof(detail), "%u of %u results differ; first vec %u row %u: got %a, want %a", bad,
                     j->rows * j->vecs, first_v, first_r, (double) gv, (double) wv);
            ok = 0;
        } else if (!guard_ok || !act_ok || !w_ok) {
            snprintf(detail, sizeof(detail), "wrote outside the result arrays:%s%s%s", guard_ok ? "" : " guard",
                     act_ok ? "" : " activations", w_ok ? "" : " weights");
            ok = 0;
        }
    }
    report(ok, what, j, best, detail);
    free(want);
    free(got);
}

static void run_random(const char * what, uint32_t rows, uint32_t cols, uint32_t vecs, int vmin, int vmax) {
    job_t j;
    random_job(&j, rows, cols, vecs, vmin, vmax);
    run_job(what, &j);
    job_free(&j);
}

/* The most vectors a job of this shape may carry (the HAL's size rule). */
static uint32_t max_fitting_vecs(uint32_t rows, uint32_t cols) {
    uint32_t v = core_max_vecs(g_core);
    while (v > 1 && !core_job_fits(g_core, rows, cols, v)) {
        v--;
    }
    return v;
}

/* #75: model M's matrices at every vector count between 1 and the most that fits, which shapes()
 * skips, so multi-vector throughput is measured at each count a prefill job can carry. Run last, so
 * every earlier job keeps its place in the log. */
static void model_m_vecs(void) {
    static const struct {
        const char * name;
        uint32_t     rows, cols;
    } s[] = { { "model M gate/up", 2560, 896 }, { "model M down", 896, 2560 }, { "model M output", 65536, 896 } };
    for (size_t i = 0; i < sizeof(s) / sizeof(s[0]); i++) {
        const uint32_t rows = g_quick && s[i].rows > 4096 ? 4096 : s[i].rows;
        char           name[64];
        snprintf(name, sizeof(name), "%s%s", s[i].name, rows != s[i].rows ? " (scaled)" : "");
        const uint32_t vmax = max_fitting_vecs(rows, s[i].cols);
        for (uint32_t v = 2; v < vmax; v++) {
            run_random(name, rows, s[i].cols, v, -127, 127);
        }
    }
}

static void shapes(void) {
    /* rows x cols. Baseline: q/o, k/v, gate/up, down, output. Model M: gate/up, down, output.
     * TinyStories-gpt-0.1-3m: cols 64 and 256. accel-lm-5M (and tiny-lm-8M): its matrices, and q/k/v and
     * gate/up stacked into one job each. */
    static const struct {
        const char * name;
        uint32_t     rows, cols;
    } s[] = {
        { "baseline q/o", 896, 896 },        { "baseline k/v", 128, 896 },     { "baseline gate/up", 4864, 896 },
        { "baseline down", 896, 4864 },      { "baseline output", 151936, 896 }, { "model M gate/up", 2560, 896 },
        { "model M down", 896, 2560 },       { "model M output", 65536, 896 },  { "tinystories 64x64", 64, 64 },
        { "tinystories 192x64", 192, 64 },   { "tinystories 256x64", 256, 64 }, { "tinystories 64x256", 64, 256 },
        { "tinystories output", 2048, 64 },  { "accel-lm-5M q/k/v/o", 288, 288 }, { "accel-lm-5M q+k+v", 864, 288 },
        { "accel-lm-5M gate/up", 768, 288 }, { "accel-lm-5M gate+up", 1536, 288 }, { "accel-lm-5M down", 288, 768 },
        { "accel-lm-5M output", 4096, 288 },
    };
    for (size_t i = 0; i < sizeof(s) / sizeof(s[0]); i++) {
        const uint32_t rows = g_quick && s[i].rows > 4096 ? 4096 : s[i].rows;
        if (rows > core_max_rows(g_core) || s[i].cols > core_max_cols(g_core)) {
            continue; /* another model's shape, outside a purpose-built v3 core's limits */
        }
        char name[64];
        snprintf(name, sizeof(name), "%s%s", s[i].name, rows != s[i].rows ? " (scaled)" : "");
        run_random(name, rows, s[i].cols, 1, -127, 127);
        const uint32_t v = max_fitting_vecs(rows, s[i].cols);
        if (v > 1) {
            run_random(name, rows, s[i].cols, v, -127, 127);
        }
    }
    const uint32_t mc = core_max_cols(g_core), wide = mc < 896 ? 288 : 896;
    char           name[64];
    for (uint32_t v = 1; v <= core_max_vecs(g_core); v++) {
        run_random("rows % 4 != 0", 37, wide, v, -128, 127);
    }
    run_random("32 columns", 5, 32, 1, -128, 127);
    snprintf(name, sizeof(name), "%u columns (the most)", mc);
    run_random(name, 3, mc, 1, -128, 127);
    run_random(name, 2, mc, core_max_vecs(g_core), -128, 127);
    snprintf(name, sizeof(name), "%u rows (v3: the most)", core_max_rows(g_core) < 4096 ? core_max_rows(g_core) : 4096u);
    run_random(name, core_max_rows(g_core) < 4096 ? core_max_rows(g_core) : 4096u, mc < 768 ? mc : 768, 1, -128, 127);
    run_random("int8 -128", 300, wide, 1, -128, 127);
    run_random("one row", 1, wide, 1, -128, 127);
}

/* Lab 2 edge cases: row i has weight scale scales[i], block b the value pair vals[b], so every row
 * meets every pair; vector v has activation scale act[v] (A16: exponent a16_edge[v]). Same cases as
 * tb_soc_gemv.cpp for v2; for Q4_0 weights 127 and -128 become 7 and -8, for A16 values 32767 and -32768. */
static const uint16_t edge_scales[] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x2004, 0x7bff, 0xfbff,
};
#define N_EDGE (sizeof(edge_scales) / sizeof(edge_scales[0]))
static const int a16_edge[] = {
    SOC_A16_EXP_MIN, SOC_A16_EXP_MIN + 1, -24, -15, -11, -1, 0, 1, SOC_A16_EXP_MAX - 1, SOC_A16_EXP_MAX,
};
#define N_A16_EDGE (sizeof(a16_edge) / sizeof(a16_edge[0]))

static int edge_val(int v, int is_act) {
    const int big = is_act ? (g_core->act == SOC_ACT_A16 ? 32767 : 127) : (g_core->wfmt == SOC_FMT_Q4_0 ? 7 : 127);
    return v == 127 ? big : v == -128 ? -big - 1 : v;
}

static void edge_job(job_t * j, uint32_t first, uint32_t nvec) {
    static const int vals[][2] = { { 0, 0 }, { 127, 127 }, { -128, -128 }, { -128, 127 }, { 1, 1 }, { -1, 1 } };
    const uint32_t   nv = sizeof(vals) / sizeof(vals[0]), ns = N_EDGE, cols = 32 * nv;
    job_alloc(j, ns, cols, nvec);
    for (uint32_t r = 0; r < ns; r++) {
        uint8_t * rec = j->w + (size_t) r * wrec(cols);
        for (uint32_t b = 0; b < nv; b++) {
            put_scale(rec, b, edge_scales[r]);
            for (uint32_t k = 0; k < 32; k++) {
                put_wval(rec, cols, 32 * b + k, edge_val(vals[b][0], 0));
            }
        }
    }
    for (uint32_t v = 0; v < nvec; v++) {
        uint8_t * rec = j->a + (size_t) v * arec(cols);
        for (uint32_t b = 0; b < nv; b++) {
            put_ascale(rec, b, g_core->act == SOC_ACT_A16 ? a16_edge[first + v] : edge_scales[first + v]);
            for (uint32_t k = 0; k < 32; k++) {
                put_aval(rec, cols, 32 * b + k, edge_val(vals[b][1], 1));
            }
        }
    }
}

static void edge_cases(void) {
    job_t          j;
    const uint32_t n_act = g_core->act == SOC_ACT_A16 ? (uint32_t) N_A16_EDGE : (uint32_t) N_EDGE;
    for (uint32_t i = 0; i < n_act; i++) {
        edge_job(&j, i, 1);
        run_job("edge: scale pairs x extreme values", &j);
        job_free(&j);
    }
    const uint32_t mv = core_max_vecs(g_core);
    for (uint32_t i = 0; mv > 1 && i < n_act; i += mv) {
        edge_job(&j, i, n_act - i < mv ? n_act - i : mv);
        run_job("edge: scale pairs, multi-vector", &j);
        job_free(&j);
    }
    /* Every FP16 subnormal and zero, both signs, as a weight scale, against activation scale 1.0. */
    job_alloc(&j, 2048, 32, 1);
    for (uint32_t r = 0; r < j.rows; r++) {
        uint8_t * rec = j.w + (size_t) r * wrec(32);
        put_scale(rec, 0, (uint16_t) (((r & 1024) << 5) | (r & 1023)));
        for (uint32_t c = 0; c < 32; c++) {
            put_wval(rec, 32, c, 1 + (int) (c % 3));
        }
    }
    put_ascale(j.a, 0, g_core->act == SOC_ACT_A16 ? 0 : 0x3c00);
    for (uint32_t c = 0; c < 32; c++) {
        put_aval(j.a, 32, c, -1 - (int) (c % 5));
    }
    run_job("edge: every FP16 subnormal", &j);
    job_free(&j);
    if (!core_exact(g_core)) {
        return;
    }
    /* Exact cores: out-of-domain inputs give the quiet NaN 0x7fc00000 exactly where the golden model does.
     * An Inf scale in row 2 and a NaN scale in row 3 make only those rows NaN; an A16 exponent out of
     * range (or soc_a16_from_f32's 0x7f NaN marker) makes every row NaN. */
    for (int k = 0; k < 4; k++) {
        random_job(&j, 6, 288, 1, -127, 127);
        if (k == 0) {
            put_scale(j.w + 2 * wrec(288), 7, 0x7c00);
            put_scale(j.w + 3 * wrec(288), 0, 0xfe00);
        } else {
            j.a[4] = (uint8_t) (int8_t) (k == 1 ? SOC_A16_EXP_MAX + 1 : k == 2 ? SOC_A16_EXP_MIN - 1 : SOC_A16_EXP_NAN);
        }
        static const char * const names[] = { "edge: Inf and NaN weight scales", "edge: activation exponent 9",
                                              "edge: activation exponent -33", "edge: activation NaN marker" };
        run_job(names[k], &j);
        job_free(&j);
    }
}

/* An error job must return its code and write nothing to either buffer; the next good job must pass. */
static void run_error(const char * what, uint32_t want, uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w,
                      uint32_t act, uint32_t res, uint32_t flags) {
    const size_t n = 4096;
    memset(iobuf.cpu, GUARD, n);
    memset(resbuf.cpu, GUARD, n);
    soc_accel_civac(resbuf.cpu, n);
    double  us;
    int64_t ret = start_and_wait(rows, cols, vecs, w, act, res, flags, &us);
    finish_or_die(ret);
    soc_accel_civac(resbuf.cpu, n);
    int clean = 1;
    for (size_t k = 0; k < n; k++) {
        clean &= iobuf.cpu[k] == GUARD && resbuf.cpu[k] == GUARD;
    }
    char detail[96];
    snprintf(detail, sizeof(detail), "AP_RETURN %" PRId64 " (%s), want %u (%s)%s", ret, err_name((uint32_t) ret), want,
             err_name(want), clean ? "" : "; wrote to memory");
    job_t j = { rows, cols, vecs, NULL, NULL, NULL };
    report(ret == (int64_t) want && clean, what, &j, us, detail);
    if (want != SOC_ACCEL_OK) {
        run_random("  next job after the error", 9, core_max_cols(g_core) < 896 ? 288 : 896,
                   core_max_vecs(g_core) < 2 ? core_max_vecs(g_core) : 2, -128, 127);
    }
}

static void errors(void) {
    const uint32_t W = wbuf.bus, A = iobuf.bus, R = resbuf.bus + 2048, TOP = (uint32_t) SOC_ACCEL_DDR_TOP;
    run_error("error: XLATE (not built)", SOC_ACCEL_ERR_FLAGS, 4, 64, 1, W, A, R, SOC_ACCEL_FLAG_XLATE);
    run_error("error: reserved flag", SOC_ACCEL_ERR_FLAGS, 4, 64, 1, W, A, R, 0x80000000u);
    run_error("error: cols 0", SOC_ACCEL_ERR_COLS, 4, 0, 1, W, A, R, 0);
    run_error("error: cols 48", SOC_ACCEL_ERR_COLS, 4, 48, 1, W, A, R, 0);
    run_error("error: cols 5,152", SOC_ACCEL_ERR_COLS, 4, 5152, 1, W, A, R, 0);
    run_error("error: rows max + 1", SOC_ACCEL_ERR_ROWS, core_max_rows(g_core) + 1, 64, 1, W, A, R, 0);
    run_error("error: vecs 0", SOC_ACCEL_ERR_VECS, 4, 64, 0, W, A, R, 0);
    run_error("error: vecs max + 1", SOC_ACCEL_ERR_VECS, 4, 64, core_max_vecs(g_core) + 1, W, A, R, 0);
    if (core_exact(g_core)) { /* v3's purpose-built limits: what v2 takes, v3 refuses */
        run_error("error: cols max + 32 (v3)", SOC_ACCEL_ERR_COLS, 4, core_max_cols(g_core) + 32, 1, W, A, R, 0);
        run_error("error: rows v2 takes (v3)", SOC_ACCEL_ERR_ROWS, SOC_ACCEL_MAX_ROWS, 64, 1, W, A, R, 0);
        run_error("error: vecs v2 takes (v3)", SOC_ACCEL_ERR_VECS, 4, 64, SOC_ACCEL_MAX_VECS, W, A, R, 0);
    }
    run_error("error: W_ADDR + 8", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W + 8, A, R, 0);
    run_error("error: ACT_ADDR + 4", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W, A + 4, R, 0);
    run_error("error: RES_ADDR + 1", SOC_ACCEL_ERR_ALIGN, 4, 64, 1, W, A, R + 1, 0);
    run_error("error: results past DDR top", SOC_ACCEL_ERR_RANGE, 5, 64, 1, W, A, TOP - 16, 0);
    run_error("error: weights past DDR top", SOC_ACCEL_ERR_RANGE, 2, 64, 1, TOP - 80, A, R, 0);
    run_error("error: activations past DDR top", SOC_ACCEL_ERR_RANGE, 4, 64, core_max_vecs(g_core) < 2 ? 1 : 2, W, TOP - 80, R, 0);
    /* Order 1, 2, 3, 6, 4, 5 (INTERFACE.md section 7): each pair breaks two checks. */
    run_error("order: FLAGS before COLS", SOC_ACCEL_ERR_FLAGS, 4, 48, 1, W, A, R, 1);
    run_error("order: COLS before ROWS", SOC_ACCEL_ERR_COLS, core_max_rows(g_core) + 1, 48, 1, W, A, R, 0);
    run_error("order: ROWS before VECS", SOC_ACCEL_ERR_ROWS, core_max_rows(g_core) + 1, 64, 0, W, A, R, 0);
    run_error("order: VECS before ALIGN", SOC_ACCEL_ERR_VECS, 4, 64, 0, W + 8, A, R, 0);
    run_error("order: ALIGN before RANGE", SOC_ACCEL_ERR_ALIGN, 5, 64, 1, W, A, TOP - 8, 0);
    run_error("probe: no range or vecs check", SOC_ACCEL_OK, 0, 0, 0, TOP - 16, TOP - 16, TOP - 16, 0);
}

static void back_to_back(int n) {
    double t0 = now_us();
    int    f0 = g_fail;
    for (int i = 0; i < n; i++) {
        const uint32_t cols = 32 * (1 + rnd() % (core_max_cols(g_core) < 1024 ? core_max_cols(g_core) / 32 : 32));
        const uint32_t rows = 1 + rnd() % 512, vecs = 1 + rnd() % core_max_vecs(g_core);
        run_random("back-to-back", rows, cols, vecs, -128, 127);
    }
    printf("back-to-back: %d jobs in %.1f ms, %d failed\n", n, (now_us() - t0) / 1e3, g_fail - f0);
}

/* 1: loaded, 0: unreadable, -1: formats this core does not compute (skipped). SOCGEMV1 (dump_vectors.py):
 * Q8_0 rows, then one Q8_0 activation. SOCGEMV2 (#104, gemv_exact.h): rows, vecs activations, then the
 * stored exact results, which exact cores also compare (v2's reference is its own FP32 order). */
static int load_vectors(job_t * j, const char * path, uint32_t * fmt_out, uint32_t * act_out) {
    FILE * f = fopen(path, "rb");
    union {
        soc_gemv_vec_header  v1;
        soc_gemv_vec2_header v2;
    } h;
    uint32_t rows = 0, cols = 0, vecs = 1, fmt = SOC_FMT_Q8_0, act = SOC_ACT_Q8_0, v2 = 0;
    if (f && fread(&h.v1, sizeof(h.v1), 1, f) == 1) {
        if (!memcmp(h.v1.magic, SOC_GEMV_VEC_MAGIC, 8)) {
            rows = h.v1.rows, cols = h.v1.cols;
        } else if (!memcmp(h.v1.magic, SOC_GEMV_VEC2_MAGIC, 8) &&
                   fread((char *) &h + sizeof(h.v1), sizeof(h.v2) - sizeof(h.v1), 1, f) == 1) {
            rows = h.v2.rows, cols = h.v2.cols, vecs = h.v2.vecs, fmt = h.v2.fmt, act = h.v2.act_fmt, v2 = 1;
        }
    }
    *fmt_out = fmt;
    *act_out = act;
    if (rows == 0 || rows > SOC_ACCEL_MAX_ROWS || cols == 0 || cols % 32 || cols > SOC_ACCEL_MAX_COLS || vecs == 0 ||
        vecs > SOC_ACCEL_MAX_VECS || !soc_weight_record_bytes(fmt, cols) || !soc_act_record_bytes(act, cols)) {
        if (f) {
            fclose(f);
        }
        return 0;
    }
    if (fmt != g_core->wfmt || act != g_core->act) {
        fclose(f);
        return -1;
    }
    job_alloc(j, rows, cols, vecs);
    const size_t n  = (size_t) rows * vecs;
    int          ok = fread(j->w, wrec(cols), rows, f) == rows && fread(j->a, arec(cols), vecs, f) == vecs;
    if (ok && v2 && core_exact(g_core)) {
        j->stored = malloc(n * sizeof(float));
        ok        = j->stored && fread(j->stored, sizeof(float), n, f) == n;
    }
    fclose(f);
    return ok;
}

static const char * fmt_name(uint32_t fmt, uint32_t act) {
    return fmt == SOC_FMT_Q4_0 ? (act == SOC_ACT_A16 ? "Q4_0 x A16" : "Q4_0 x Q8_0")
                               : (act == SOC_ACT_A16 ? "Q8_0 x A16" : "Q8_0 x Q8_0");
}

static int by_name(const void * a, const void * b) {
    return strcmp(*(char * const *) a, *(char * const *) b);
}

static void vector_files(const char * dir) {
    DIR * d = opendir(dir);
    if (!d) {
        printf("FAIL cannot open %s\n", dir);
        g_fail++;
        return;
    }
    char ** names = NULL;
    size_t  n = 0;
    for (struct dirent * e; (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        if (l > 4 && !strcmp(e->d_name + l - 4, ".bin")) {
            names        = realloc(names, (n + 1) * sizeof(*names));
            names[n++]   = strdup(e->d_name);
        }
    }
    closedir(d);
    qsort(names, n, sizeof(*names), by_name);
    for (size_t i = 0; i < n; i++) {
        char  path[4096];
        job_t    j;
        uint32_t fmt, act;
        snprintf(path, sizeof(path), "%s/%s", dir, names[i]);
        const int loaded = load_vectors(&j, path, &fmt, &act);
        if (loaded < 0) {
            g_skip++;
            printf("skip %-38s (%s: core %s computes %s)\n", names[i], fmt_name(fmt, act), g_core->name,
                   fmt_name(g_core->wfmt, g_core->act));
        } else if (!loaded) {
            printf("FAIL cannot read %s\n", path);
            g_fail++;
        } else if (j.rows > core_max_rows(g_core) || j.cols > core_max_cols(g_core)) {
            g_skip++;
            printf("skip %-38s (%u x %u: outside core %s's limits)\n", names[i], j.rows, j.cols, g_core->name);
            job_free(&j);
        } else if (j.vecs > core_max_vecs(g_core)) {
            /* one job per vector, each against its own stored results: the core takes fewer vectors */
            for (uint32_t v = 0; v < j.vecs; v++) {
                job_t one;
                job_alloc(&one, j.rows, j.cols, 1);
                memcpy(one.w, j.w, (size_t) j.rows * wrec(j.cols));
                memcpy(one.a, j.a + (size_t) v * arec(j.cols), arec(j.cols));
                if (j.stored) {
                    one.stored = malloc((size_t) j.rows * sizeof(float));
                    memcpy(one.stored, j.stored + (size_t) v * j.rows, (size_t) j.rows * sizeof(float));
                }
                char what[300];
                snprintf(what, sizeof(what), "%s v%u", names[i], v);
                run_job(what, &one);
                job_free(&one);
            }
            job_free(&j);
        } else {
            run_job(names[i], &j);
            job_free(&j);
        }
        free(names[i]);
    }
    free(names);
    if (n == 0) {
        printf("FAIL no .bin files in %s\n", dir);
        g_fail++;
    }
}

static void probe(void) {
    double  us;
    int64_t ret = start_and_wait(0, 0, 0, 0, 0, 0, 0, &us);
    finish_or_die(ret);
    const uint32_t ver = accel_rd(SOC_ACCEL_HW_VERSION), caps = accel_rd(SOC_ACCEL_HW_CAPS);
    g_caps             = caps;
    if (core_exact(g_core)) { /* v3: bit 1 is ENGINE, bit 2 KV8 (#125), bits 7:5 the design (INTERFACE.md 11.1) */
        printf("probe: AP_RETURN %" PRId64 ", HW_VERSION 0x%08x, HW_CAPS 0x%08x (xlate %u, engine %u, kv8 %u, design %u, max_vecs %u, "
               "max_blocks %u), %.1f us\n",
               ret, ver, caps, caps & SOC_ACCEL_CAP_XLATE, (caps & SOC_V3_CAP_ENGINE) ? 1u : 0u, (caps & SOC_V3_CAP_KV8) ? 1u : 0u,
               SOC_V3_CAP_DESIGN(caps),
               SOC_ACCEL_CAP_MAX_VECS(caps), SOC_ACCEL_CAP_MAX_BLOCKS(caps), us);
    } else {
        printf("probe: AP_RETURN %" PRId64 ", HW_VERSION 0x%08x, HW_CAPS 0x%08x (xlate %u, nacc 2^%u, max_vecs %u, "
               "max_blocks %u), %.1f us\n",
               ret, ver, caps, caps & SOC_ACCEL_CAP_XLATE, SOC_ACCEL_CAP_NACC_LOG2(caps), SOC_ACCEL_CAP_MAX_VECS(caps),
               SOC_ACCEL_CAP_MAX_BLOCKS(caps), us);
    }
    /* Field by field against the headers, so this test cannot pass by matching itself. v3: no NACC
     * (exact), the design code in bits 7:5 (soc_accel_v3.h); v1/v2: NACC, bits 7:5 zero. */
    const int common = ret == SOC_ACCEL_OK && ver == core_version(g_core) && !(caps & SOC_ACCEL_CAP_XLATE) &&
                       SOC_ACCEL_CAP_MAX_VECS(caps) == core_max_vecs(g_core) &&
                       SOC_ACCEL_CAP_MAX_BLOCKS(caps) == core_max_cols(g_core) / SOC_ACCEL_BLOCK;
    /* v3: bit 1 is ENGINE (the token job, INTERFACE.md 11.1), bit 2 KV8 (only with ENGINE), bits 4:3 zero */
    const int ok = common && (core_exact(g_core) ? ((caps >> 3) & 3u) == 0 && (!(caps & SOC_V3_CAP_KV8) || (caps & SOC_V3_CAP_ENGINE)) &&
                                                       SOC_V3_CAP_DESIGN(caps) == g_core->design
                                                 : SOC_ACCEL_CAP_NACC_LOG2(caps) == SOC_ACCEL_NACC_LOG2 &&
                                                       (caps & 0xE0u) == 0);
    job_t j = { 0, 0, 0, NULL, NULL, NULL };
    report(ok, "probe: HW_VERSION, HW_CAPS", &j, us,
           ok ? "" : core_exact(g_core) ? "not this v3 design (soc_accel_v3.h)" : "does not match soc_accel_regs.h");
    if (!ok) {
        printf("%d jobs, %d failed\nRESULT: FAIL (wrong IP or bitstream; not running jobs)\n", g_jobs, g_fail);
        exit(1);
    }
}

/* --engine: the token job on real tokens (INTERFACE.md 11.5). The model image built from the GGUF as the
 * HAL builds it, the KV cache and the logits in three device buffers; the prompt's tokens from run.txt as
 * token jobs through the registers; every token's 4,096 logits and every K and V record against
 * soc_eng_forward from the same image, bit for bit; the time per token from AP_START to finished. */
static uint32_t run_tokens(const char * run_dir, uint32_t * tok, uint32_t max) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/run.txt", run_dir);
    FILE *   f = fopen(path, "r");
    static char line[65536];
    uint32_t n = 0;
    while (f && fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "tokens ", 7)) {
            char * p = line + 7, *e;
            for (unsigned long v; n < max && (v = strtoul(p, &e, 10), e != p); p = e) {
                tok[n++] = (uint32_t) v;
            }
        }
    }
    if (f) {
        fclose(f);
    }
    return n;
}

static void engine_test(const char * model_path, const char * run_dir, uint32_t want_tokens) {
    static soc_gguf_tensor ts[64];
    static soc_eng_model   M, MI;
    const int              nt = soc_gguf_load(model_path, ts, 64);
    if (nt <= 0 || soc_eng_model_from_gguf(ts, nt, &M) != 0 || M.fmt != g_core->wfmt) {
        printf("FAIL cannot load %s as a model of core %s's format\n", model_path, g_core->name);
        g_fail++;
        return;
    }
    uint32_t       tok[SOC_V3_CTX];
    const uint32_t ntok = run_tokens(run_dir, tok, SOC_V3_CTX);
    const uint32_t n    = want_tokens && want_tokens < ntok ? want_tokens : ntok;
    const size_t   isz  = soc_eng_image_bytes(M.fmt, M.layers, SOC_V3_VOCAB);
    accel_buf      img = { 0 }, kv = { 0 }, lg = { 0 };
    uint8_t *      host = malloc(isz);
    uint32_t       vocab;
    if (!host || accel_dev_alloc(isz, &img, 0) != 0 || accel_dev_alloc(SOC_V3_KV_BYTES, &kv, 0) != 0 ||
        accel_dev_alloc(SOC_V3_LOGITS_BYTES, &lg, g_cached) != 0 ||
        soc_eng_build_image(&M, g_core->design, SOC_V3_VOCAB, host, isz) != isz ||
        soc_eng_parse_image(host, isz, g_core->design, &MI, &vocab) != SOC_ACCEL_OK) {
        printf("FAIL cannot set up the engine test (buffers of %zu + %llu + %u bytes, or the image)\n", isz,
               (unsigned long long) SOC_V3_KV_BYTES, SOC_V3_LOGITS_BYTES);
        g_fail++;
        free(host);
        return;
    }
    memcpy(img.cpu, host, isz);
    printf("engine: %s, %u layers, image %zu bytes at 0x%08x, KV cache at 0x%08x, logits at 0x%08x; %u of %u tokens of %s\n",
           model_path, MI.layers, isz, img.bus, kv.bus, lg.bus, n, ntok, run_dir);
    static soc_eng_tables T;
    soc_eng_tables_init(&T);
    soc_eng_kv kvg;
    for (uint32_t l = 0; l < MI.layers; l++) {
        kvg.k[l] = calloc(SOC_V3_CTX, SOC_V3_KV_RECORD_BYTES);
        kvg.v[l] = calloc(SOC_V3_CTX, SOC_V3_KV_RECORD_BYTES);
    }
    /* #125: an engine with HW_CAPS KV8 keeps A8 records: the golden model at 8 bits, records compared at their size */
    soc_eng_kv_bits   = (g_caps & SOC_V3_CAP_KV8) ? 8 : 16;
    const uint32_t rb = SOC_V3_KV_RECORD_BYTES_FOR(g_caps);
    printf("engine: KV records %s, %u bytes\n", rb == SOC_V3_KV8_RECORD_BYTES ? "A8" : "A16", rb);
    double tsum = 0, tmin = 1e30, tmax = 0, rsum = 0, rmin = 1e30, rmax = 0;
    int    f0   = g_fail;
    uint32_t rn = 0;
    for (uint32_t pos = 0; pos < n; pos++) {
        int32_t want[SOC_V3_VOCAB];
        memset(lg.cpu, GUARD, SOC_V3_LOGITS_BYTES);
        soc_accel_civac(lg.cpu, SOC_V3_LOGITS_BYTES);
        g_timeout_ns = soc_v3_token_timeout_ns((uint32_t) isz, MI.layers, pos);
        double        us;
        if (g_settle_us) {
            const struct timespec ts_settle = { (time_t) (g_settle_us / 1000000u), (long) (g_settle_us % 1000000u) * 1000L };
            nanosleep(&ts_settle, NULL);
        }
        const int64_t rc = start_and_wait(tok[pos], pos, 1, img.bus, kv.bus, lg.bus, SOC_V3_FLAG_TOKEN, &us);
        g_timeout_ns     = 0;
        finish_or_die(rc);
        soc_accel_civac(lg.cpu, SOC_V3_LOGITS_BYTES);
        soc_eng_forward(&MI, &T, &kvg, tok[pos], pos, want, NULL);
        uint32_t bad = 0, kvbad = 0, first = 0;
        for (uint32_t i = 0; i < SOC_V3_VOCAB; i++) {
            int32_t got;
            memcpy(&got, lg.cpu + 4 * i, 4);
            if (got != want[i] && bad++ == 0) {
                first = i;
            }
        }
        for (uint32_t l = 0; l < MI.layers; l++) {
            kvbad += memcmp(kv.cpu + SOC_V3_KV_KR(0, l, pos, rb), kvg.k[l] + (size_t) pos * rb, rb) != 0;
            kvbad += memcmp(kv.cpu + SOC_V3_KV_VR(0, l, pos, rb), kvg.v[l] + (size_t) pos * rb, rb) != 0;
        }
        /* --repeat-token: the same job again, back to back, with no CPU work between (it rewrites position
         * pos's K and V records with the same values, so the results are the same); its logits must match */
        double rt[64];
        uint32_t nr = g_tok_repeat < 64 ? g_tok_repeat : 64, rbad = 0;
        for (uint32_t r = 0; r < nr; r++) {
            /* the guard bytes again before each repeat, outside its timed window, so a repeat that writes no
             * logits fails instead of passing on the previous job's (the first run's logits are already checked) */
            memset(lg.cpu, GUARD, SOC_V3_LOGITS_BYTES);
            soc_accel_civac(lg.cpu, SOC_V3_LOGITS_BYTES);
            g_timeout_ns = soc_v3_token_timeout_ns((uint32_t) isz, MI.layers, pos);
            const int64_t rr = start_and_wait(tok[pos], pos, 1, img.bus, kv.bus, lg.bus, SOC_V3_FLAG_TOKEN, &rt[r]);
            g_timeout_ns     = 0;
            finish_or_die(rr);
            soc_accel_civac(lg.cpu, SOC_V3_LOGITS_BYTES);
            rbad += rr != SOC_ACCEL_OK || memcmp(lg.cpu, want, sizeof(want)) != 0;
        }
        const int ok = rc == SOC_ACCEL_OK && bad == 0 && kvbad == 0 && rbad == 0;
        g_jobs++;
        g_fail += !ok;
        tsum += us, tmin = us < tmin ? us : tmin, tmax = us > tmax ? us : tmax;
        printf("%-4s token %5u at position %3u  %9.1f us  rc %" PRId64 ", %u of 4096 logits differ (first %u), %u KV records differ",
               ok ? "ok" : "FAIL", tok[pos], pos, us, rc, bad, first, kvbad);
        if (nr) {
            printf("; repeats");
            for (uint32_t r = 0; r < nr; r++) {
                printf(" %.1f", rt[r]);
                rsum += rt[r], rmin = rt[r] < rmin ? rt[r] : rmin, rmax = rt[r] > rmax ? rt[r] : rmax, rn++;
            }
            printf(" us%s", rbad ? " (FAIL: a repeat differs)" : "");
        }
        printf("\n");
        fflush(stdout);
    }
    printf("engine: %u tokens, %d failed; per token %.1f us mean (%.1f .. %.1f): %.1f tokens/s from the engine alone\n", n,
           g_fail - f0, tsum / n, tmin, tmax, 1e6 * n / tsum);
    if (g_load != LOAD_SPIN) {
        static const char * const names[] = { "spin", "idle", "alu", "l1", "ddr-rd", "ddr-rw" };
        printf("engine: CPU load %s during each job (AP_CTRL every ~10 us); work done %" PRIu64 "\n", names[g_load], g_load_work);
    }
    if (rn) {
        printf("engine: %u back-to-back repeats: per token %.1f us mean (%.1f .. %.1f): %.1f tokens/s\n", rn, rsum / rn, rmin, rmax,
               1e6 * rn / rsum);
    }
    for (uint32_t l = 0; l < MI.layers; l++) {
        free(kvg.k[l]), free(kvg.v[l]);
    }
    free(host);
    soc_eng_model_free(&M);
    soc_gguf_free(ts, nt);
}

int main(int argc, char ** argv) {
    const char * vectors = NULL, *eng_model = NULL, *eng_run = NULL;
    uint32_t     eng_tokens = 0;
    g_core               = &ACCEL_CORES[0];
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--core") && i + 1 < argc) {
            g_core = accel_core_find(argv[++i]);
            if (!g_core) {
                fprintf(stderr, "unknown core %s (v2, A16Q8, A16Q4)\n", argv[i]);
                return 2;
            }
        } else if (!strcmp(argv[i], "--quick")) {
            g_quick = 1;
        } else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) {
            g_repeat = atoi(argv[++i]);
            g_repeat = g_repeat < 1 ? 1 : g_repeat;
        } else if (!strcmp(argv[i], "--vectors") && i + 1 < argc) {
            vectors = argv[++i];
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            g_rng = strtoull(argv[++i], NULL, 0) | 1;
        } else if (!strcmp(argv[i], "--cached")) {
            g_cached = 1;
        } else if (!strcmp(argv[i], "--engine") && i + 2 < argc) {
            eng_model = argv[++i];
            eng_run   = argv[++i];
        } else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) {
            eng_tokens = (uint32_t) atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--repeat-token") && i + 1 < argc) {
            g_tok_repeat = (uint32_t) atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--settle-us") && i + 1 < argc) {
            g_settle_us = (uint32_t) atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--hp1-rdqos") && i + 1 < argc) {
            const unsigned long q = strtoul(argv[++i], NULL, 0);
            if (q > 15 || hp1_set((uint32_t) q) != 0) {
                fprintf(stderr, "cannot set --hp1-rdqos %lu (0 to 15)\n", q);
                return 2;
            }
        } else if (!strcmp(argv[i], "--cpu-load") && i + 1 < argc) {
            static const char * const names[] = { "spin", "idle", "alu", "l1", "ddr-rd", "ddr-rw" };
            const char * m = argv[++i];
            g_load = -1;
            for (int k = 0; k < 6; k++) {
                if (!strcmp(m, names[k])) { g_load = k; }
            }
            if (g_load < 0) {
                fprintf(stderr, "unknown --cpu-load %s (spin, idle, alu, l1, ddr-rd, ddr-rw)\n", m);
                return 2;
            }
            if (!g_load_buf) {
                g_load_buf = calloc((16u << 20) / 8, 8);
                for (size_t k = 0; g_load_buf && k < (16u << 20) / 8; k++) { g_load_buf[k] = k; }
                if (!g_load_buf) { fprintf(stderr, "cannot allocate the load buffer\n"); return 2; }
            }
        } else {
            fprintf(stderr,
                    "usage: %s [--core v2|A16Q8|A16Q4] [--quick] [--repeat N] [--vectors DIR] [--seed S] [--cached]\n"
                    "          [--engine MODEL.gguf RUN_DIR [--tokens N] [--repeat-token R] [--settle-us U]\n"
                    "           [--cpu-load spin|idle|alu|l1|ddr-rd|ddr-rw] [--hp1-rdqos 0..15]]\n"
                    "          the token job instead of the GEMV tests; R: each job R more times back to back (at most 64),\n"
                    "          U: sleep U us before each token's first job\n",
                    argv[0]);
            return 2;
        }
    }
    printf("accel_test: core %s (%s)\n", g_core->name, g_core->what);
    printf("accel_test: %s, limits: %u columns, %u rows, %u vectors; repeat %d%s%s\n", accel_dev_name(),
           core_max_cols(g_core), core_max_rows(g_core), core_max_vecs(g_core), g_repeat, g_quick ? ", quick" : "",
           g_cached ? ", cacheable result buffer" : "");
    char err[256];
    if (accel_dev_open(err, sizeof(err)) != 0) {
        printf("FAIL %s\nRESULT: FAIL\n", err);
        return 1;
    }
    if (accel_dev_alloc(IO_ALLOC, &iobuf, 0) != 0 || accel_dev_alloc(IO_ALLOC, &resbuf, g_cached) != 0) {
        printf("FAIL cannot allocate the %u-byte I/O and result buffers\nRESULT: FAIL\n", IO_ALLOC);
        return 1;
    }
    /* Largest weight buffer CMA gives, halving on failure (it fragments over a board's uptime). */
    for (size_t s = W_ALLOC_MAX; s >= W_ALLOC_MIN && accel_dev_alloc(s, &wbuf, 0) != 0; s /= 2) {
    }
    if (!wbuf.cpu) {
        printf("FAIL cannot allocate a weight buffer of %u MB or more\nRESULT: FAIL\n", W_ALLOC_MIN >> 20);
        return 1;
    }
    printf("buffers: weights %zu MB at 0x%08x, I/O %zu KB at 0x%08x, results %zu KB at 0x%08x\n", wbuf.size >> 20,
           wbuf.bus, iobuf.size >> 10, iobuf.bus, resbuf.size >> 10, resbuf.bus);

    probe();
    if (eng_model) { /* the token job only */
        engine_test(eng_model, eng_run, eng_tokens);
        printf("%d jobs, %d failed, %d skipped\nRESULT: %s\n", g_jobs, g_fail, g_skip, g_fail ? "FAIL" : "PASS");
        return g_fail ? 1 : 0;
    }
    errors();
    shapes();
    edge_cases();
    if (vectors) {
        vector_files(vectors);
    }
    back_to_back(g_quick ? 50 : 500);
    model_m_vecs();
    printf("%d jobs, %d failed, %d skipped\nRESULT: %s\n", g_jobs, g_fail, g_skip, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
