/* Test of the exact fixed-point golden model (gemv_exact.h, #104).
 *
 *   test_gemv_exact [--cases FILE] [vector files...]
 *
 * Cases, Q8_0 x Q8_0 and Q4_0 x Q8_0: random rows at the model's widths and up to SOC_ACCEL_MAX_COLS;
 * extreme scales (largest finite, smallest subnormal, mixed); every FP16 subnormal scale; values at
 * the format's limits; exact and near cancellation; Inf/NaN scales. Checks here:
 *   - the float orders (hardware order for Q8_0, ggml generic order for Q4_0) agree with the exact result
 *     within half of soc_gemv_tol(), as any correct order must
 *   - pack/unpack round trips, job vs single rows, NaN for exponent-31 scales
 *   - with SOC_GOLDEN_WITH_GGML: ggml_vec_dot_q8_0_q8_0 and ggml_vec_dot_q4_0_q8_0 within soc_gemv_close()
 * --cases FILE writes every finite case and its result for check_exact.py, which recomputes each one in
 * arbitrary precision (Python fractions) and requires the same FP32 bits.
 * Vector files (SOCGEMV2, from capture_vectors): the stored exact results must equal soc_gemv_exact_job,
 * and the stored ggml results must be within soc_gemv_close(). */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gemv_exact.h"
#include "gemv_q8_0.h"

#ifdef SOC_GOLDEN_WITH_GGML
void ggml_cpu_init(void);
void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q4_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
#endif

static long  n_rows, n_fail, n_ggml;
static FILE * g_cases;

static void * xmalloc(size_t n) {
    void * p = calloc(1, n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint32_t rng(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static void fail(const char * what, uint32_t fmt, uint32_t cols, const char * msg, double got, double want) {
    if (n_fail < 20) {
        printf("FAIL %s (%s, %u cols): %s: got %.9g, want %.9g\n", what, fmt == SOC_FMT_Q8_0 ? "Q8_0" : "Q4_0", cols,
               msg, got, want);
    }
    n_fail++;
}

/* One row: every check that applies, and the case file. */
static void check_row(const char * what, uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    const float  ex = soc_gemv_row_exact(fmt, cols, w, a);
    const double S  = soc_gemv_row_abs_sum_fmt(fmt, cols, w, a);
    const float  fo = fmt == SOC_FMT_Q8_0 ? soc_gemv_row_hw(cols, w, a) : soc_gemv_row_q4_0_cpu_generic(cols, w, a);
    n_rows++;
    if (!(fabs((double) fo - (double) ex) <= 0.5 * soc_gemv_tol(cols, S))) {
        fail(what, fmt, cols, "float order vs exact beyond half the tolerance", fo, ex);
    }
#ifdef SOC_GOLDEN_WITH_GGML
    {
        const uint32_t nb = cols / SOC_ACCEL_BLOCK;
        float          g;
        if (fmt == SOC_FMT_Q8_0) {
            soc_q8_0_block * wb = xmalloc(nb * sizeof(*wb));
            soc_q8_0_block * ab = xmalloc(nb * sizeof(*ab));
            soc_gemv_unpack_row(cols, w, wb);
            soc_gemv_unpack_row(cols, a, ab);
            ggml_vec_dot_q8_0_q8_0((int) cols, &g, 0, wb, 0, ab, 0, 1);
            free(wb);
            free(ab);
        } else {
            soc_q4_0_block * wb = xmalloc(nb * sizeof(*wb));
            soc_q8_0_block * ab = xmalloc(nb * sizeof(*ab));
            soc_q4_0_unpack_row(cols, w, wb);
            soc_gemv_unpack_row(cols, a, ab);
            ggml_vec_dot_q4_0_q8_0((int) cols, &g, 0, wb, 0, ab, 0, 1);
            free(wb);
            free(ab);
        }
        n_ggml++;
        /* x86 AVX2 overflows for an activation of -128 against a negative Q8_0 weight (INTERFACE.md 8);
         * the generators below keep activations in -127 .. 127 for that reason. */
        if (!soc_gemv_close(g, ex, cols, S)) {
            fail(what, fmt, cols, "ggml vs exact beyond the tolerance", g, ex);
        }
    }
#endif
    if (g_cases && isfinite(ex)) {
        const uint32_t hdr[3] = { fmt, cols, f32_bits(ex) };
        fwrite(hdr, sizeof(hdr), 1, g_cases);
        fwrite(w, soc_weight_record_bytes(fmt, cols), 1, g_cases);
        fwrite(a, SOC_ACCEL_RECORD_BYTES(cols), 1, g_cases);
    }
}

/* Scale generators. */
static uint16_t fp16_random(uint32_t max_exp) {
    return (uint16_t) (((rng() & 1) << 15) | ((rng() % (max_exp + 1)) << 10) | (rng() & 0x3ff));
}

typedef enum { SC_RANDOM, SC_MODEL, SC_MAX, SC_MIN_SUB, SC_MIXED, SC_SUBNORMAL } scale_kind;

static uint16_t pick_scale(scale_kind k) {
    switch (k) {
        case SC_MODEL: /* about 2^-12 .. 2^-4, as in real weights and activations */
            return (uint16_t) (((rng() & 1) << 15) | ((3 + rng() % 9) << 10) | (rng() & 0x3ff));
        case SC_MAX:
            return (rng() & 1) ? 0xfbffu : 0x7bffu; /* +-65504 */
        case SC_MIN_SUB:
            return (rng() & 1) ? 0x8001u : 0x0001u; /* +-2^-24 */
        case SC_MIXED:
            return (rng() & 1) ? ((rng() & 1) ? 0x7bffu : 0x0001u) : fp16_random(30);
        case SC_SUBNORMAL:
            return (uint16_t) (((rng() & 1) << 15) | (1 + rng() % 0x3ff));
        default:
            return fp16_random(30);
    }
}

/* Fill one weight record (fmt) and one Q8_0 activation record. lim: 1 = values at the format's limits. */
static void make_row(uint32_t fmt, uint32_t cols, uint8_t * w, uint8_t * a, scale_kind ks, int lim) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK, sb = SOC_ACCEL_SCALE_BYTES(cols);
    memset(w, 0, soc_weight_record_bytes(fmt, cols));
    memset(a, 0, SOC_ACCEL_RECORD_BYTES(cols));
    for (uint32_t b = 0; b < nb; b++) {
        const uint16_t dw = pick_scale(ks), da = pick_scale(ks);
        w[2 * b] = (uint8_t) dw;
        w[2 * b + 1] = (uint8_t) (dw >> 8);
        a[2 * b] = (uint8_t) da;
        a[2 * b + 1] = (uint8_t) (da >> 8);
    }
    for (uint32_t i = 0; i < cols; i++) {
        a[sb + i] = (uint8_t) (int8_t) (lim ? ((rng() & 1) ? 127 : -127) : (int) (rng() % 255) - 127);
    }
    if (fmt == SOC_FMT_Q8_0) {
        for (uint32_t i = 0; i < cols; i++) {
            w[sb + i] = (uint8_t) (int8_t) (lim ? ((rng() & 1) ? 127 : -128) : (int) (rng() % 256) - 128);
        }
    } else {
        for (uint32_t i = 0; i < cols / 2; i++) {
            w[sb + i] = (uint8_t) (lim ? ((rng() & 1) ? 0x00 : 0xff) /* -8 or +7 */ : rng() & 0xff);
        }
    }
}

static const uint32_t FMTS[2] = { SOC_FMT_Q8_0, SOC_FMT_Q4_0 };

static void random_cases(void) {
    static const uint32_t widths[] = { 32, 64, 288, 768, 896, 2048, SOC_ACCEL_MAX_COLS };
    for (int f = 0; f < 2; f++) {
        const uint32_t fmt = FMTS[f];
        uint8_t *      w   = xmalloc(soc_weight_record_bytes(fmt, SOC_ACCEL_MAX_COLS));
        uint8_t *      a   = xmalloc(SOC_ACCEL_RECORD_BYTES(SOC_ACCEL_MAX_COLS));
        for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++) {
            for (int k = SC_RANDOM; k <= SC_SUBNORMAL; k++) {
                for (int lim = 0; lim < 2; lim++) {
                    for (int n = 0; n < (widths[i] > 1024 ? 4 : 40); n++) {
                        make_row(fmt, widths[i], w, a, (scale_kind) k, lim);
                        check_row("random", fmt, widths[i], w, a);
                    }
                }
            }
        }
        free(w);
        free(a);
    }
}

/* Every FP16 subnormal (and zero) as the weight scale, against extreme and ordinary activation scales. */
static void subnormal_sweep(void) {
    for (int f = 0; f < 2; f++) {
        const uint32_t fmt = FMTS[f], cols = 64;
        uint8_t *      w   = xmalloc(soc_weight_record_bytes(fmt, cols));
        uint8_t *      a   = xmalloc(SOC_ACCEL_RECORD_BYTES(cols));
        for (uint32_t m = 0; m < 0x400; m++) {
            make_row(fmt, cols, w, a, SC_MODEL, 0);
            const uint16_t d = (uint16_t) ((rng() & 1) << 15 | m), da = (m & 1) ? 0x7bffu : 0x0001u;
            w[0] = (uint8_t) d;
            w[1] = (uint8_t) (d >> 8);
            a[0] = (uint8_t) da;
            a[1] = (uint8_t) (da >> 8);
            check_row("subnormal sweep", fmt, cols, w, a);
        }
        free(w);
        free(a);
    }
}

/* Block 1 is block 0 with the activation negated, plus a small perturbation: the large terms cancel
 * exactly and the result is decided by tiny terms far below the large ones' rounding. */
static void cancellation_cases(void) {
    for (int f = 0; f < 2; f++) {
        const uint32_t fmt = FMTS[f], cols = 128, sb = SOC_ACCEL_SCALE_BYTES(cols);
        uint8_t *      w   = xmalloc(soc_weight_record_bytes(fmt, cols));
        uint8_t *      a   = xmalloc(SOC_ACCEL_RECORD_BYTES(cols));
        const uint32_t wvb = fmt == SOC_FMT_Q8_0 ? 32 : 16;
        for (int n = 0; n < 400; n++) {
            make_row(fmt, cols, w, a, SC_MODEL, n % 2);
            /* blocks 0 and 1: same weights and scales, negated activation */
            memcpy(w + 2, w, 2);
            memcpy(w + sb + wvb, w + sb, wvb);
            memcpy(a + 2, a, 2);
            for (int j = 0; j < 32; j++) {
                a[sb + 32 + j] = (uint8_t) (int8_t) -(int8_t) a[sb + j];
            }
            /* blocks 2 and 3: a tiny scale (exact zero result when n % 4 == 0) */
            const uint16_t tiny = (n % 4 == 0) ? 0x0000u : (uint16_t) (rng() % 0x400);
            w[4] = (uint8_t) tiny;
            w[5] = (uint8_t) (tiny >> 8);
            w[6] = (uint8_t) tiny;
            w[7] = (uint8_t) (tiny >> 8);
            check_row("cancellation", fmt, cols, w, a);
            if (n % 4 == 0 && f32_bits(soc_gemv_row_exact(fmt, cols, w, a)) != 0) {
                fail("cancellation", fmt, cols, "exact zero must give +0", soc_gemv_row_exact(fmt, cols, w, a), 0);
            }
        }
        free(w);
        free(a);
    }
}

static void unit_checks(void) {
    /* Q4_0 nibble order: element j in byte j's low nibble, element j+16 in its high nibble, value - 8.
     * Weights 1 at element 0 only (byte 0 = 0x89: low 9 -> +1, high 8 -> 0), others 0 (nibble 8). */
    const uint32_t cols = 32, sb = SOC_ACCEL_SCALE_BYTES(cols);
    uint8_t        w[SOC_Q4_0_RECORD_BYTES(32)], a[SOC_ACCEL_RECORD_BYTES(32)];
    memset(w, 0x88, sizeof(w));
    memset(a, 0, sizeof(a));
    w[0] = 0x00, w[1] = 0x3c; /* 1.0 */
    a[0] = 0x00, a[1] = 0x3c;
    for (int j = 0; j < 32; j++) {
        a[sb + j] = (uint8_t) (j + 1);
    }
    for (int j = 0; j < 32; j++) {
        memset(w + sb, 0x88, 16);
        w[sb + j % 16] = j < 16 ? 0x89 : 0x98;
        const float r = soc_gemv_row_exact(SOC_FMT_Q4_0, cols, w, a);
        n_rows++;
        if (r != (float) (j + 1)) {
            fail("Q4_0 nibble order", SOC_FMT_Q4_0, cols, "element picked", r, j + 1);
        }
    }
    /* pack/unpack round trip */
    soc_q4_0_block blk[1];
    uint8_t        w2[sizeof(w)];
    soc_q4_0_unpack_row(cols, w, blk);
    soc_q4_0_pack_row(cols, blk, w2);
    if (memcmp(w, w2, 2) != 0 || memcmp(w + sb, w2 + sb, 16) != 0) { /* scale padding is not data */
        fail("Q4_0 pack/unpack", SOC_FMT_Q4_0, cols, "round trip", 0, 1);
    }
    /* Inf/NaN scales give the quiet NaN, from either side */
    for (int side = 0; side < 2; side++) {
        uint8_t * p = side ? a : w;
        const uint8_t s0 = p[0], s1 = p[1];
        p[0] = 0x00, p[1] = 0x7c; /* +Inf */
        n_rows++;
        if (f32_bits(soc_gemv_row_exact(SOC_FMT_Q4_0, cols, w, a)) != 0x7fc00000u) {
            fail("Inf scale", SOC_FMT_Q4_0, cols, "must give 0x7fc00000", soc_gemv_row_exact(SOC_FMT_Q4_0, cols, w, a), NAN);
        }
        p[0] = s0, p[1] = s1;
    }
    /* job vs rows, both formats, 8 vectors, tails untouched */
    for (int f = 0; f < 2; f++) {
        const uint32_t fmt = FMTS[f], rows = 37, c = 288, vecs = SOC_ACCEL_MAX_VECS;
        const size_t   wb = soc_weight_record_bytes(fmt, c), ab = SOC_ACCEL_RECORD_BYTES(c);
        uint8_t *      W  = xmalloc(rows * wb);
        uint8_t *      A  = xmalloc(vecs * ab);
        uint8_t *      tmp = xmalloc(ab);
        const size_t   stride = SOC_GEMV_RES_STRIDE(rows);
        float *        R  = xmalloc(vecs * stride * sizeof(float));
        for (uint32_t r = 0; r < rows; r++) {
            make_row(fmt, c, W + r * wb, tmp, SC_MODEL, 0);
        }
        for (uint32_t v = 0; v < vecs; v++) {
            uint8_t * junk = xmalloc(wb);
            make_row(fmt, c, junk, A + v * ab, SC_MODEL, 0);
            free(junk);
        }
        for (size_t i = 0; i < vecs * stride; i++) {
            R[i] = -1234.5f;
        }
        soc_gemv_exact_job(fmt, rows, c, vecs, W, A, R);
        for (uint32_t v = 0; v < vecs; v++) {
            for (size_t r = 0; r < stride; r++) {
                const float want = r < rows ? soc_gemv_row_exact(fmt, c, W + r * wb, A + v * ab) : -1234.5f;
                n_rows++;
                if (f32_bits(R[v * stride + r]) != f32_bits(want)) {
                    fail("job vs rows", fmt, c, r < rows ? "result" : "tail written", R[v * stride + r], want);
                }
            }
        }
        free(W);
        free(A);
        free(tmp);
        free(R);
    }
}

/* SOCGEMV2 file from capture_vectors. Returns 0 if it cannot be read. */
static int vector_file(const char * path) {
    FILE *               f = fopen(path, "rb");
    soc_gemv_vec2_header h;
    if (!f || fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, SOC_GEMV_VEC2_MAGIC, 8) != 0 ||
        !soc_weight_record_bytes(h.fmt, h.cols) || h.rows == 0 || h.cols == 0 || h.cols % 32 ||
        h.cols > SOC_ACCEL_MAX_COLS || h.vecs == 0 || h.vecs > SOC_ACCEL_MAX_VECS) {
        if (f) {
            fclose(f);
        }
        return 0;
    }
    const size_t wb = soc_weight_record_bytes(h.fmt, h.cols), ab = SOC_ACCEL_RECORD_BYTES(h.cols);
    const size_t stride = SOC_GEMV_RES_STRIDE(h.rows), n = (size_t) h.vecs * h.rows;
    uint8_t *    W = xmalloc(h.rows * wb);
    uint8_t *    A = xmalloc(h.vecs * ab);
    float *      E = xmalloc(n * sizeof(float));
    float *      G = xmalloc(n * sizeof(float));
    float *      R = xmalloc(h.vecs * stride * sizeof(float));
    const int    ok = fread(W, wb, h.rows, f) == h.rows && fread(A, ab, h.vecs, f) == h.vecs &&
                   fread(E, sizeof(float), n, f) == n && fread(G, sizeof(float), n, f) == n && fgetc(f) == EOF;
    fclose(f);
    if (ok) {
        long bad_exact = 0, bad_ggml = 0;
        soc_gemv_exact_job(h.fmt, h.rows, h.cols, h.vecs, W, A, R);
        for (uint32_t v = 0; v < h.vecs; v++) {
            for (uint32_t r = 0; r < h.rows; r++) {
                const float e = E[(size_t) v * h.rows + r], g = G[(size_t) v * h.rows + r];
                bad_exact += f32_bits(R[v * stride + r]) != f32_bits(e);
                bad_ggml += !soc_gemv_close(g, e, h.cols, soc_gemv_row_abs_sum_fmt(h.fmt, h.cols, W + r * wb, A + v * ab));
            }
        }
        n_rows += (long) n;
        printf("%s: %s %u x %u, %u vec(s): exact %s, ggml within tolerance %ld of %zu\n", h.name,
               h.fmt == SOC_FMT_Q8_0 ? "Q8_0" : "Q4_0", h.rows, h.cols, h.vecs, bad_exact ? "MISMATCH" : "bit exact",
               (long) n - bad_ggml, n);
        n_fail += (bad_exact != 0) + (bad_ggml != 0);
    }
    free(W);
    free(A);
    free(E);
    free(G);
    free(R);
    return ok;
}

int main(int argc, char ** argv) {
#ifdef SOC_GOLDEN_WITH_GGML
    ggml_cpu_init();
#endif
    int first_file = 1;
    if (argc > 2 && !strcmp(argv[1], "--cases")) {
        g_cases = fopen(argv[2], "wb");
        if (!g_cases) {
            perror(argv[2]);
            return 2;
        }
        fwrite("SOCEXCT1", 8, 1, g_cases);
        first_file = 3;
    }
    unit_checks();
    random_cases();
    subnormal_sweep();
    cancellation_cases();
    printf("generated cases: %ld rows checked, %ld against ggml, %ld failed\n", n_rows, n_ggml, n_fail);
    for (int i = first_file; i < argc; i++) {
        if (!vector_file(argv[i])) {
            printf("FAIL cannot read %s\n", argv[i]);
            n_fail++;
        }
    }
    if (g_cases) {
        fclose(g_cases);
    }
    printf("RESULT: %s (%ld failed)\n", n_fail ? "FAIL" : "PASS", n_fail);
    return n_fail != 0;
}
