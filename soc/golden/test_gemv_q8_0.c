/* Host and AArch64 test for the GEMV golden model.
 * Optional references: -DSOC_GOLDEN_WITH_LAB2 (Lab 2 part 3 scalar kernel, renamed lab2_vec_dot_q8_0_q8_0)
 * and -DSOC_GOLDEN_WITH_GGML (ggml CPU library: generic and native kernels).
 * Usage: test_gemv_q8_0 [vector files...]
 */
#include "gemv_q8_0.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*vec_dot_fn)(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

#ifdef SOC_GOLDEN_WITH_LAB2
void lab2_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
#endif
#ifdef SOC_GOLDEN_WITH_GGML
void ggml_cpu_init(void);
void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q8_0_q8_0_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
#endif

enum {
    CHK_ROUNDTRIP,
    CHK_HW_EXACT,
    CHK_GENERIC_EXACT,
    CHK_NEON_EXACT,
    CHK_HW_GENERIC,
    CHK_MULTI,
    CHK_PIECES,
    CHK_LAB2,
    CHK_GGML_GENERIC,
    CHK_GGML_NATIVE_TOL,
    CHK_GGML_NATIVE_BITS,
    CHK_COUNT
};

static const char * chk_name[CHK_COUNT] = {
    "pack/unpack round trip",
    "hw order vs exact (bound)",
    "cpu-generic order, both variants, vs exact",
    "neon order, all variants, vs exact",
    "hw vs cpu-generic (tolerance)",
    "multi-vector job vs single rows (bit exact)",
    "row pieces vs whole job (bit exact)",
    "cpu-generic unfused vs Lab 2 part 3 (bit exact)",
    "cpu-generic vs ggml generic (bit exact)",
    "hw vs ggml native (tolerance)",
    "neon emulation vs ggml native (bit exact)",
};

static long n_pass[CHK_COUNT], n_fail[CHK_COUNT];
static long n_rows;
static long native_skipped;
static double worst_ratio;
#ifdef SOC_GOLDEN_WITH_GGML
/* Bit-exact checks against ggml: one golden variant must match ggml on every row. */
static long ggml_rows;
static long gen_match[2];
#if defined(__aarch64__)
static long neon_match[4];
#endif

static void variant_result(int chk, const long * match, int n, const char * label) {
    int best = 0;
    for (int v = 1; v < n; v++) {
        if (match[v] > match[best]) {
            best = v;
        }
    }
    n_pass[chk] = match[best];
    n_fail[chk] = ggml_rows - match[best];
    printf("%s: best golden variant %d matches %ld of %ld rows\n", label, best, match[best], ggml_rows);
}
#endif

static void record(int chk, int ok, const char * what, uint32_t r, double got, double want) {
    if (ok) {
        n_pass[chk]++;
        return;
    }
    if (n_fail[chk] < 5) {
        fprintf(stderr, "FAIL %s: %s row %u got %.9g want %.9g\n", chk_name[chk], what, r, got, want);
    }
    n_fail[chk]++;
}

/* malloc that reports and exits instead of returning NULL */
static void * xmalloc(size_t n) {
    void * p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "FAIL out of memory (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}

static uint32_t rng_state = 0x9e3779b9u;

static uint32_t rng(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

/* exact value of one row: every t_b is exact in double, the sum has error far below the bound */
static double exact_row(uint32_t cols, const soc_q8_0_block * w, const soc_q8_0_block * a) {
    double s = 0.0;
    for (uint32_t b = 0; b < cols / SOC_ACCEL_BLOCK; b++) {
        int32_t dot = 0;
        for (int j = 0; j < (int) SOC_ACCEL_BLOCK; j++) {
            dot += (int32_t) w[b].qs[j] * (int32_t) a[b].qs[j];
        }
        s += (double) dot * (double) soc_fp16_to_fp32(w[b].d) * (double) soc_fp16_to_fp32(a[b].d);
    }
    return s;
}

static void check_row(const char * what, uint32_t r, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    soc_q8_0_block wb[SOC_ACCEL_MAX_BLOCKS], ab[SOC_ACCEL_MAX_BLOCKS];
    uint8_t rt[SOC_ACCEL_MAX_RECORD_BYTES];
    const size_t rb = SOC_ACCEL_RECORD_BYTES(cols);

    soc_gemv_unpack_row(cols, w, wb);
    soc_gemv_unpack_row(cols, a, ab);
    soc_gemv_pack_row(cols, wb, rt);
    record(CHK_ROUNDTRIP, memcmp(rt, w, rb) == 0, what, r, 0, 0);

    const float  hw  = soc_gemv_row_hw(cols, w, a);
    const float  gen = soc_gemv_row_cpu_generic(cols, w, a, 0);
    const float  genf = soc_gemv_row_cpu_generic(cols, w, a, 1);
    const double S   = soc_gemv_row_abs_sum(cols, w, a);
    const double ex  = exact_row(cols, wb, ab);
    const double one = soc_gemv_tol(cols, S) / 2.0;
    n_rows++;

    record(CHK_HW_EXACT, fabs(hw - ex) <= one, what, r, hw, ex);
    record(CHK_GENERIC_EXACT, fabs(gen - ex) <= one && fabs(genf - ex) <= one, what, r, gen, ex);
    {
        int ok = 1;
        float bad = 0.0f;
        for (int v = 0; v < 4; v++) {
            const float n = soc_gemv_row_cpu_neon(cols, w, a, v);
            if (fabs(n - ex) > one) {
                ok = 0;
                bad = n;
            }
        }
        record(CHK_NEON_EXACT, ok, what, r, bad, ex);
    }
    record(CHK_HW_GENERIC, soc_gemv_close(hw, gen, cols, S), what, r, hw, gen);
    if (S > 0 && hw != gen) {
        const double ratio = fabs((double) hw - (double) gen) / soc_gemv_tol(cols, S);
        if (ratio > worst_ratio) {
            worst_ratio = ratio;
        }
    }

#ifdef SOC_GOLDEN_WITH_LAB2
    {
        float lab2 = 0.0f;
        lab2_vec_dot_q8_0_q8_0((int) cols, &lab2, 0, wb, 0, ab, 0, 1);
        record(CHK_LAB2, memcmp(&lab2, &gen, 4) == 0, what, r, gen, lab2);
    }
#endif
#ifdef SOC_GOLDEN_WITH_GGML
    {
        float g_gen = 0.0f, g_nat = 0.0f;
        ggml_vec_dot_q8_0_q8_0_generic((int) cols, &g_gen, 0, wb, 0, ab, 0, 1);
        ggml_vec_dot_q8_0_q8_0((int) cols, &g_nat, 0, wb, 0, ab, 0, 1);
        ggml_rows++;
        gen_match[0] += memcmp(&g_gen, &gen, 4) == 0;
        gen_match[1] += memcmp(&g_gen, &genf, 4) == 0;
#if defined(__x86_64__)
        /* ggml's AVX2 kernel computes _mm256_sign_epi8(y, x) with x = weights, y = activation: an activation
         * of -128 where the weight is negative overflows (INTERFACE.md section 8). ggml's quantizer never
         * makes -128. A weight of -128 is computed correctly there. */
        int has_m128 = 0;
        for (uint32_t b = 0; b < cols / SOC_ACCEL_BLOCK; b++) {
            for (int j = 0; j < (int) SOC_ACCEL_BLOCK; j++) {
                has_m128 |= ab[b].qs[j] == -128 && wb[b].qs[j] < 0;
            }
        }
        if (has_m128) {
            native_skipped++;
        } else
#endif
        record(CHK_GGML_NATIVE_TOL, soc_gemv_close(hw, g_nat, cols, S), what, r, hw, g_nat);
#if defined(__aarch64__)
        for (int v = 0; v < 4; v++) {
            const float n = soc_gemv_row_cpu_neon(cols, w, a, v);
            neon_match[v] += memcmp(&n, &g_nat, 4) == 0;
        }
#endif
    }
#endif
}

static void rand_values(soc_q8_0_block * blk, uint32_t nb, int lo, int hi) {
    for (uint32_t b = 0; b < nb; b++) {
        for (int j = 0; j < (int) SOC_ACCEL_BLOCK; j++) {
            blk[b].qs[j] = (int8_t) (lo + (int) (rng() % (uint32_t) (hi - lo + 1)));
        }
    }
}

/* finite FP16 with exponent field 0..max_exp, random sign */
static uint16_t rand_fp16(uint32_t max_exp) {
    const uint32_t e = rng() % (max_exp + 1);
    return (uint16_t) ((rng() & 0x8000u) | (e << 10) | (rng() & 0x3ffu));
}

static void run_case(const char * what, uint32_t rows, uint32_t cols, soc_q8_0_block * wblk, const soc_q8_0_block * ablk) {
    const size_t rb = SOC_ACCEL_RECORD_BYTES(cols);
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    uint8_t * w = xmalloc(rb * rows);
    uint8_t a[SOC_ACCEL_MAX_RECORD_BYTES];
    float * res = xmalloc(sizeof(float) * rows);
    soc_gemv_pack_row(cols, ablk, a);
    for (uint32_t r = 0; r < rows; r++) {
        soc_gemv_pack_row(cols, wblk + (size_t) nb * r, w + rb * r);
    }
    soc_gemv_hw(rows, cols, w, a, res);
    for (uint32_t r = 0; r < rows; r++) {
        if (memcmp(&res[r], &(float) { soc_gemv_row_hw(cols, w + rb * r, a) }, 4) != 0) {
            fprintf(stderr, "FAIL soc_gemv_hw differs from soc_gemv_row_hw: %s row %u\n", what, r);
            n_fail[CHK_HW_EXACT]++;
        }
        check_row(what, r, cols, w + rb * r, a);
    }
    free(w);
    free(res);
}

static void edge_cases(void) {
    static const uint16_t scales[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x2004, 0x7bff, 0xfbff,
    };
    static const int vals[][2] = { { 0, 0 }, { 127, 127 }, { -128, -128 }, { -128, 127 }, { 1, 1 }, { -1, 1 } };
    const uint32_t ns = sizeof(scales) / sizeof(scales[0]);
    const uint32_t nv = sizeof(vals) / sizeof(vals[0]);
    const uint32_t cols = 256, nb = cols / SOC_ACCEL_BLOCK;
    soc_q8_0_block a[SOC_ACCEL_MAX_BLOCKS], w[SOC_ACCEL_MAX_BLOCKS];

    /* every scale pair with constant extreme values */
    for (uint32_t i = 0; i < ns; i++) {
        for (uint32_t k = 0; k < ns; k++) {
            for (uint32_t v = 0; v < nv; v++) {
                for (uint32_t b = 0; b < nb; b++) {
                    w[b].d = scales[i];
                    a[b].d = scales[k];
                    memset(w[b].qs, vals[v][0] & 0xff, SOC_ACCEL_BLOCK);
                    memset(a[b].qs, vals[v][1] & 0xff, SOC_ACCEL_BLOCK);
                }
                run_case("edge: scale pairs x extreme values", 1, cols, w, a);
            }
        }
    }
    /* alternating signs cancel exactly, and mixed subnormal/normal scales per block */
    for (uint32_t b = 0; b < nb; b++) {
        w[b].d = scales[b % ns];
        a[b].d = scales[(b * 5 + 3) % ns];
        for (int j = 0; j < (int) SOC_ACCEL_BLOCK; j++) {
            w[b].qs[j] = (int8_t) ((j & 1) ? -127 : 127);
            a[b].qs[j] = 127;
        }
    }
    run_case("edge: cancelling signs, mixed scales", 1, cols, w, a);
}

static void random_cases(void) {
    static const uint32_t col_set[] = { 32, 64, 96, 256, 896, 4864, SOC_ACCEL_MAX_COLS };
    const uint32_t rows = 64;
    soc_q8_0_block * w = xmalloc(sizeof(soc_q8_0_block) * SOC_ACCEL_MAX_BLOCKS * rows);
    soc_q8_0_block a[SOC_ACCEL_MAX_BLOCKS];
    for (uint32_t c = 0; c < sizeof(col_set) / sizeof(col_set[0]); c++) {
        const uint32_t cols = col_set[c], nb = cols / SOC_ACCEL_BLOCK;
        for (int kind = 0; kind < 3; kind++) {
            /* kind 0: quantizer-like scales; 1: any finite scale up to 2^5; 2: subnormal scales only */
            /* ggml's quantizer gives -127..127; the wide-scale set also covers -128 */
            const int lo = kind == 1 ? -128 : -127;
            rand_values(w, nb * rows, lo, 127);
            rand_values(a, nb, lo, 127);
            for (uint32_t b = 0; b < nb * rows; b++) {
                w[b].d = kind == 0 ? (uint16_t) (0x1000u + rng() % 0x1400u) : kind == 1 ? rand_fp16(20) : (uint16_t) (rng() & 0x83ffu);
            }
            for (uint32_t b = 0; b < nb; b++) {
                a[b].d = kind == 0 ? (uint16_t) (0x1c00u + rng() % 0x1400u) : kind == 1 ? rand_fp16(20) : (uint16_t) (rng() & 0x83ffu);
            }
            run_case(kind == 0 ? "random: quantizer-like scales" : kind == 1 ? "random: wide scales" : "random: subnormal scales",
                     rows, cols, w, a);
        }
    }
    free(w);
}

/* Multi-vector jobs and row pieces (INTERFACE.md sections 1, 3.4 and 4.2). Every result must have the
 * same bits as soc_gemv_row_hw of its row and vector alone, the tail of each result array must be left
 * alone, and a job over rows row0 .. row0+n-1 must give the same bits as those rows of the whole job. */
static void multi_vector_cases(void) {
    static const uint32_t col_set[] = { 32, 896, 2560, 4864 };
    static const uint32_t row_set[] = { 1, 3, 37 };
    static const uint32_t vec_set[] = { 1, 2, 3, SOC_ACCEL_MAX_VECS };
    const uint32_t vmax = SOC_ACCEL_MAX_VECS;
    for (uint32_t c = 0; c < sizeof(col_set) / sizeof(col_set[0]); c++) {
        const uint32_t cols = col_set[c], nb = cols / SOC_ACCEL_BLOCK;
        const size_t rb = SOC_ACCEL_RECORD_BYTES(cols);
        for (uint32_t ri = 0; ri < sizeof(row_set) / sizeof(row_set[0]); ri++) {
            const uint32_t rows = row_set[ri];
            const size_t stride = SOC_GEMV_RES_STRIDE(rows);
            soc_q8_0_block * blk = xmalloc(sizeof(soc_q8_0_block) * nb);
            uint8_t * w = xmalloc(rb * rows);
            uint8_t * a = xmalloc(rb * vmax);
            float * res = xmalloc(sizeof(float) * stride * vmax);
            float * part = xmalloc(sizeof(float) * stride * vmax);
            for (uint32_t r = 0; r < rows + vmax; r++) {
                rand_values(blk, nb, -127, 127);
                for (uint32_t b = 0; b < nb; b++) {
                    blk[b].d = (uint16_t) ((r < rows ? 0x1000u : 0x1c00u) + rng() % 0x1400u);
                }
                soc_gemv_pack_row(cols, blk, r < rows ? w + rb * r : a + rb * (r - rows));
            }
            for (uint32_t vi = 0; vi < sizeof(vec_set) / sizeof(vec_set[0]); vi++) {
                const uint32_t vecs = vec_set[vi];
                memset(res, 0xa5, sizeof(float) * stride * vmax);
                soc_gemv_hw_job(rows, cols, vecs, w, a, res);
                int ok = 1;
                for (uint32_t v = 0; v < vecs; v++) {
                    for (uint32_t r = 0; r < rows; r++) {
                        const float want = soc_gemv_row_hw(cols, w + rb * r, a + rb * v);
                        ok &= memcmp(&res[stride * v + r], &want, 4) == 0;
                    }
                    for (size_t t = rows; t < stride; t++) {
                        uint32_t bits;
                        memcpy(&bits, &res[stride * v + t], 4);
                        ok &= bits == 0xa5a5a5a5u;
                    }
                }
                record(CHK_MULTI, ok, "multi-vector job", rows, (double) vecs, (double) cols);
                /* split the rows in two pieces at every possible point */
                int pieces_ok = 1;
                for (uint32_t cut = 1; cut < rows; cut++) {
                    for (uint32_t pc = 0; pc < 2; pc++) {
                        const uint32_t row0 = pc ? cut : 0, n = pc ? rows - cut : cut;
                        const size_t ps = SOC_GEMV_RES_STRIDE(n);
                        soc_gemv_hw_job(n, cols, vecs, w + rb * row0, a, part);
                        for (uint32_t v = 0; v < vecs; v++) {
                            pieces_ok &= memcmp(&part[ps * v], &res[stride * v + row0], 4 * (size_t) n) == 0;
                        }
                    }
                }
                if (rows > 1) {
                    record(CHK_PIECES, pieces_ok, "row pieces", rows, (double) vecs, (double) cols);
                }
            }
            free(blk);
            free(w);
            free(a);
            free(res);
            free(part);
        }
    }
}

static int vector_file(const char * path) {
    FILE * f = fopen(path, "rb");
    soc_gemv_vec_header h;
    if (!f || fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, SOC_GEMV_VEC_MAGIC, 8) != 0) {
        fprintf(stderr, "FAIL cannot read vector file %s\n", path);
        if (f) {
            fclose(f);
        }
        return 0;
    }
    if (h.cols == 0 || h.cols % SOC_ACCEL_BLOCK || h.cols > SOC_ACCEL_MAX_COLS || h.rows == 0) {
        fprintf(stderr, "FAIL bad shape in %s: %u x %u\n", path, h.rows, h.cols);
        fclose(f);
        return 0;
    }
    const size_t rb = SOC_ACCEL_RECORD_BYTES(h.cols);
    /* The header is untrusted: the file must hold exactly rows weight records and one activation record. */
    long here = ftell(f), size = -1;
    if (here >= 0 && fseek(f, 0, SEEK_END) == 0) {
        size = ftell(f);
    }
    if (size < 0 || fseek(f, here, SEEK_SET) != 0 ||
        (unsigned long long) size - (unsigned long long) here != (unsigned long long) rb * ((unsigned long long) h.rows + 1)) {
        fprintf(stderr, "FAIL %s: size does not match %u rows x %u cols\n", path, h.rows, h.cols);
        fclose(f);
        return 0;
    }
    uint8_t * w = xmalloc(rb * h.rows);
    uint8_t a[SOC_ACCEL_MAX_RECORD_BYTES];
    const int ok = fread(w, rb, h.rows, f) == h.rows && fread(a, rb, 1, f) == 1;
    fclose(f);
    if (!ok) {
        fprintf(stderr, "FAIL short vector file %s\n", path);
        free(w);
        return 0;
    }
    char what[160];
    snprintf(what, sizeof(what), "vectors: %.64s", h.name);
    for (uint32_t r = 0; r < h.rows; r++) {
        check_row(what, r, h.cols, w + rb * r, a);
    }
    printf("  %-56.64s %6u rows x %4u cols\n", h.name, h.rows, h.cols);
    free(w);
    return 1;
}

int main(int argc, char ** argv) {
#ifdef SOC_GOLDEN_WITH_GGML
    ggml_cpu_init();
#endif
    int files_ok = 1;
    printf("SOC_ACCEL_NACC = %u\n", SOC_ACCEL_NACC);
    printf("SOC_ACCEL_MAX_VECS = %u\n", SOC_ACCEL_MAX_VECS);
    edge_cases();
    random_cases();
    multi_vector_cases();
    if (argc > 1) {
        printf("vector files:\n");
    }
    for (int i = 1; i < argc; i++) {
        files_ok &= vector_file(argv[i]);
    }

    long fails = files_ok ? 0 : 1;
    printf("\n");
#ifdef SOC_GOLDEN_WITH_GGML
    variant_result(CHK_GGML_GENERIC, gen_match, 2, "ggml generic (variant 1 = fused)");
#if defined(__aarch64__)
    variant_result(CHK_GGML_NATIVE_BITS, neon_match, 4, "ggml neon (variant bits: 1 = fused lanes, 2 = fused tail)");
#endif
#endif
    printf("\n%-46s %10s %8s\n", "check", "pass", "fail");
    for (int c = 0; c < CHK_COUNT; c++) {
        if (n_pass[c] + n_fail[c] == 0) {
            printf("%-46s %19s\n", chk_name[c], "not run");
            continue;
        }
        printf("%-46s %10ld %8ld\n", chk_name[c], n_pass[c], n_fail[c]);
        fails += n_fail[c];
    }
    printf("\nrows checked: %ld\n", n_rows);
    if (native_skipped) {
        printf("rows with -128 left out of the x86 native comparison: %ld\n", native_skipped);
    }
    printf("worst hw-vs-generic difference: %.3g of the tolerance\n", worst_ratio);
    printf("%s\n", fails ? "RESULT: FAIL" : "RESULT: PASS");
    return fails ? 1 : 0;
}
