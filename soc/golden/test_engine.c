/* Stage tests of the engine golden model (engine.h, #81 Part B) against #104's whole-model reference
 * tensors (ggml, F32): each stage fed the reference's own input, its output compared with the
 * reference's output. Unit checks first (rounding, A16 from exact values, the rsqrt).
 *
 *   test_engine GOLDEN_DIR MODEL_DIR
 *     GOLDEN_DIR  #104's download: <model>/<prompt>/{pp,dec0}/ref/<tensor>.f32, shapes.txt, ../run.txt
 *     MODEL_DIR   the GGUF files (<model>.gguf): the norm weights and, for the full pass, every matrix
 *
 * Last, the full forward pass: each prompt's tokens, then the generated one, through soc_eng_forward with
 * its own GEMVs and KV cache; per-layer residuals and logits against a double-precision forward pass of the
 * same weights, with ggml's (the reference tensors) against the same; the top token must be the one the
 * model generated.
 * Errors are relative RMS (|ours - ref| / |ref| over the tensor) and the largest error per element in
 * units of the reference block's maximum. Next to each: the same measures for ggml's own Q8_0
 * quantization of the reference (what the CPU path's activations lose), as a yardstick. */
#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <stddef.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"
#include "gemv_q8_0.h"
#include "soc_accel_v3.h"

static long g_checks, g_fail;

static void * xmalloc(size_t n) {
    void * p = calloc(1, n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

static void check(int ok, const char * what) {
    g_checks++;
    if (!ok) {
        g_fail++;
        printf("FAIL %s\n", what);
    }
}

/* ---- GGUF: the F32 tensors only ---- */
typedef struct {
    char     name[96];
    uint64_t n;
    float *  data;
} f32_tensor;

static int rd(FILE * f, void * p, size_t n) {
    return fread(p, 1, n, f) == n;
}

static int skip_value(FILE * f, uint32_t t) {
    static const int sz[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) {
        uint64_t n;
        return rd(f, &n, 8) && fseek(f, (long) n, SEEK_CUR) == 0;
    }
    if (t == 9) {
        uint32_t et;
        uint64_t n;
        if (!rd(f, &et, 4) || !rd(f, &n, 8)) {
            return 0;
        }
        for (uint64_t i = 0; i < n; i++) {
            if (!skip_value(f, et)) {
                return 0;
            }
        }
        return 1;
    }
    return t < 13 && fseek(f, sz[t], SEEK_CUR) == 0;
}

static int gguf_f32(const char * path, f32_tensor * out, int max) {
    FILE *   f = fopen(path, "rb");
    char     magic[4];
    uint32_t ver;
    uint64_t nt, nkv;
    if (!f || !rd(f, magic, 4) || memcmp(magic, "GGUF", 4) || !rd(f, &ver, 4) || !rd(f, &nt, 8) || !rd(f, &nkv, 8)) {
        if (f) {
            fclose(f);
        }
        return -1;
    }
    uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl;
        char     key[256] = { 0 };
        uint32_t t;
        if (!rd(f, &kl, 8) || kl >= sizeof(key) || !rd(f, key, kl) || !rd(f, &t, 4)) {
            fclose(f);
            return -1;
        }
        if (!strcmp(key, "general.alignment") && t == 4) {
            rd(f, &align, 4);
        } else if (!skip_value(f, t)) {
            fclose(f);
            return -1;
        }
    }
    int       n = 0;
    uint64_t *offs = xmalloc(sizeof(uint64_t) * nt);
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl, dims[4] = { 1, 1, 1, 1 };
        uint32_t nd, ty;
        char     name[96] = { 0 };
        if (!rd(f, &nl, 8) || nl >= sizeof(name) || !rd(f, name, nl) || !rd(f, &nd, 4) || nd > 4) {
            fclose(f);
            free(offs);
            return -1;
        }
        for (uint32_t d = 0; d < nd; d++) {
            rd(f, &dims[d], 8);
        }
        rd(f, &ty, 4);
        rd(f, &offs[i], 8);
        if (ty == 0 && n < max) {
            strcpy(out[n].name, name);
            out[n].n    = dims[0] * dims[1] * dims[2] * dims[3];
            out[n].data = (float *) (uintptr_t) i; /* tensor index for now */
            n++;
        }
    }
    const long base = (ftell(f) + (long) align - 1) / (long) align * (long) align;
    for (int k = 0; k < n; k++) {
        const uint64_t idx = (uint64_t) (uintptr_t) out[k].data;
        out[k].data        = xmalloc(sizeof(float) * out[k].n);
        if (fseek(f, base + (long) offs[idx], SEEK_SET) || !rd(f, out[k].data, sizeof(float) * out[k].n)) {
            fclose(f);
            free(offs);
            return -1;
        }
    }
    free(offs);
    fclose(f);
    return n;
}

static const float * find(const f32_tensor * t, int n, const char * name) {
    for (int i = 0; i < n; i++) {
        if (!strcmp(t[i].name, name)) {
            return t[i].data;
        }
    }
    return NULL;
}

/* ---- GGUF: every tensor, raw ---- */
typedef struct {
    char      name[96];
    uint32_t  type;
    uint64_t  ne[4];
    uint8_t * data;
} gguf_tensor;

static uint64_t tensor_bytes(const gguf_tensor * t) {
    const uint64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    return t->type == 0 ? 4 * n : t->type == SOC_FMT_Q4_0 ? n / 32 * 18 : t->type == SOC_FMT_Q8_0 ? n / 32 * 34 : 0;
}

static int gguf_all(const char * path, gguf_tensor * out, int max) {
    FILE *   f = fopen(path, "rb");
    char     magic[4];
    uint32_t ver, align = 32;
    uint64_t nt, nkv;
    if (!f || !rd(f, magic, 4) || memcmp(magic, "GGUF", 4) || !rd(f, &ver, 4) || !rd(f, &nt, 8) || !rd(f, &nkv, 8) ||
        nt > (uint64_t) max) {
        if (f) {
            fclose(f);
        }
        return -1;
    }
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl;
        char     key[256] = { 0 };
        uint32_t t;
        if (!rd(f, &kl, 8) || kl >= sizeof(key) || !rd(f, key, kl) || !rd(f, &t, 4)) {
            fclose(f);
            return -1;
        }
        if (!strcmp(key, "general.alignment") && t == 4) {
            rd(f, &align, 4);
        } else if (!skip_value(f, t)) {
            fclose(f);
            return -1;
        }
    }
    uint64_t * offs = xmalloc(sizeof(uint64_t) * nt);
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl;
        uint32_t nd;
        memset(&out[i], 0, sizeof(out[i]));
        out[i].ne[0] = out[i].ne[1] = out[i].ne[2] = out[i].ne[3] = 1;
        if (!rd(f, &nl, 8) || nl >= sizeof(out[i].name) || !rd(f, out[i].name, nl) || !rd(f, &nd, 4) || nd > 4) {
            fclose(f);
            free(offs);
            return -1;
        }
        for (uint32_t d = 0; d < nd; d++) {
            rd(f, &out[i].ne[d], 8);
        }
        rd(f, &out[i].type, 4);
        rd(f, &offs[i], 8);
    }
    const long base = (ftell(f) + (long) align - 1) / (long) align * (long) align;
    for (uint64_t i = 0; i < nt; i++) {
        const uint64_t nb = tensor_bytes(&out[i]);
        out[i].data       = xmalloc(nb);
        if (!nb || fseek(f, base + (long) offs[i], SEEK_SET) || !rd(f, out[i].data, nb)) {
            fclose(f);
            free(offs);
            return -1;
        }
    }
    free(offs);
    fclose(f);
    return (int) nt;
}

static const gguf_tensor * tensor(const gguf_tensor * t, int n, const char * name) {
    for (int i = 0; i < n; i++) {
        if (!strcmp(t[i].name, name)) {
            return &t[i];
        }
    }
    return NULL;
}

/* A ggml matrix (ne0 = cols, ne1 = rows) as weight records of its own format. */
static uint8_t * pack_matrix(const gguf_tensor * t) {
    const uint32_t cols = (uint32_t) t->ne[0], rows = (uint32_t) t->ne[1], nb = cols / 32;
    const size_t   wb   = soc_weight_record_bytes(t->type, cols);
    uint8_t *      rec  = xmalloc(wb * rows);
    for (uint32_t r = 0; r < rows; r++) {
        if (t->type == SOC_FMT_Q4_0) {
            soc_q4_0_pack_row(cols, (const soc_q4_0_block *) (const void *) (t->data + (size_t) r * nb * 18), rec + r * wb);
        } else {
            soc_gemv_pack_row(cols, (const soc_q8_0_block *) (const void *) (t->data + (size_t) r * nb * 34), rec + r * wb);
        }
    }
    return rec;
}

/* A matrix as doubles, rows x cols, dequantized exactly. */
static double * dequant_matrix(const gguf_tensor * t) {
    const uint32_t cols = (uint32_t) t->ne[0], rows = (uint32_t) t->ne[1], nb = cols / 32;
    double *       w    = xmalloc(sizeof(double) * rows * cols);
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t * blk = t->data + ((size_t) r * nb + b) * (t->type == SOC_FMT_Q4_0 ? 18 : 34);
            const double    d   = soc_fp16_to_fp32((uint16_t) (blk[0] | (blk[1] << 8)));
            for (uint32_t j = 0; j < 32; j++) {
                const int q = t->type == SOC_FMT_Q4_0 ? (j < 16 ? (blk[2 + j] & 0x0f) : (blk[2 + j - 16] >> 4)) - 8
                                                      : (int8_t) blk[2 + j];
                w[(size_t) r * cols + 32 * b + j] = q * d;
            }
        }
    }
    return w;
}

/* ---- reference tensors ---- */
static float * load_ref(const char * dir, const char * name, long * count) {
    char path[8192];
    snprintf(path, sizeof(path), "%s/ref/%s.f32", dir, name);
    FILE * f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    float * d = xmalloc((size_t) bytes);
    *count    = rd(f, d, (size_t) bytes) ? bytes / 4 : 0;
    fclose(f);
    return d;
}

/* ---- error statistics ---- */
typedef struct {
    double se, sr, worst; /* sum of squared error, sum of squared reference, worst error / block max */
    double qse, qworst;   /* the same for ggml's Q8_0 of the reference */
    long   n;
} err_t;

static void err_add_d(err_t * e, const double * ref, const double * ours, uint32_t n, uint32_t blk) {
    for (uint32_t b = 0; b < n / blk; b++) {
        double mx = 0;
        for (uint32_t j = 0; j < blk; j++) {
            mx = fmax(mx, fabs(ref[blk * b + j]));
        }
        const double d = mx / 127.0;
        for (uint32_t j = 0; j < blk; j++) {
            const double r = ref[blk * b + j], err = ours[blk * b + j] - r, q = d ? nearbyint(r / d) * d - r : 0;
            e->se += err * err;
            e->sr += r * r;
            e->qse += q * q;
            if (mx > 0) {
                e->worst  = fmax(e->worst, fabs(err) / mx);
                e->qworst = fmax(e->qworst, fabs(q) / mx);
            }
        }
    }
    e->n += n;
}

static void err_add(err_t * e, const float * ref, const double * ours, uint32_t n) {
    double r[SOC_ENG_FFN];
    for (uint32_t i = 0; i < n; i++) {
        r[i] = ref[i];
    }
    err_add_d(e, r, ours, n, 32);
}

/* Ours and ggml's, both against double precision. Full pass: ours must be closer to exact than ggml (the
 * CPU path), within tol relative RMS. */
static void err_pair_report_tol(const char * what, const err_t * ours, const err_t * ggml, double tol) {
    const double ro = sqrt(ours->se / ours->sr), rg = sqrt(ggml->se / ggml->sr);
    char         line[256];
    snprintf(line, sizeof(line), "%-34s %8ld values: ours rel RMS %.2e worst %.2e | ggml rel RMS %.2e worst %.2e", what,
             ours->n, ro, ours->worst, rg, ggml->worst);
    printf("%s\n", line);
    check(ours->n > 0 && ro <= tol && ro <= rg, line);
}

/* Attention errors: ours and ggml's, both against double precision from the same F32 inputs. */
static void err_pair_report(const char * what, const err_t * ours, const err_t * ggml) {
    const double ro = sqrt(ours->se / ours->sr), rg = sqrt(ggml->se / ggml->sr);
    char         line[256];
    snprintf(line, sizeof(line), "%-34s %8ld values: ours rel RMS %.2e worst %.2e | ggml rel RMS %.2e worst %.2e", what,
             ours->n, ro, ours->worst, rg, ggml->worst);
    printf("%s\n", line);
    /* ours must be at least as accurate as ggml's own computation, and within 1e-4 relative RMS */
    check(ours->n > 0 && ro <= 1e-4 && ro <= rg && ours->worst <= fmax(ggml->worst, 1e-4), line);
}

static void err_report(const char * what, const err_t * e, double max_rel_rms, double max_worst) {
    const double rr = sqrt(e->se / e->sr), qr = sqrt(e->qse / e->sr);
    char         line[256];
    snprintf(line, sizeof(line), "%-34s %8ld values: rel RMS %.2e (Q8_0 %.2e), worst %.2e of block max (Q8_0 %.2e)", what,
             e->n, rr, qr, e->worst, e->qworst);
    printf("%s\n", line);
    check(e->n > 0 && rr <= max_rel_rms && e->worst <= max_worst, line);
}

/* ---- unit checks ---- */
static void unit_checks(void) {
    check(soc_eng_rshift_even(5, 1) == 2 && soc_eng_rshift_even(7, 1) == 4 && soc_eng_rshift_even(-5, 1) == -2 &&
              soc_eng_rshift_even(-7, 1) == -4 && soc_eng_rshift_even(6, 2) == 2 && soc_eng_rshift_even(10, 2) == 2,
          "rshift_even: ties to even, both signs");
    check(soc_eng_x32_from_f32(1.0f) == (1 << 19) && soc_eng_x32_from_f32(-4096.0f) == INT32_MIN &&
              soc_eng_x32_from_f32(5000.0f) == INT32_MAX && soc_eng_x32_from_f32(ldexpf(3.0f, -21)) == 1,
          "x32_from_f32: scale, saturation, ties to even (0.75 LSB -> 1, i.e. 3 x 2^-21)");
    check(soc_eng_x32_from_sum((soc_eng_i128) 1 << 56) == (1 << 19), "x32_from_sum: 1.0");
    /* the HAL's logit conversion (INTERFACE.md 11.8): one rounding, through double */
    check(soc_v3_logit_to_f32(524288) == 1.0f && soc_v3_logit_to_f32(-1310720) == -2.5f &&
              soc_v3_logit_to_f32(17825793) == 34.0f && soc_v3_logit_to_f32(1) == ldexpf(1.0f, -19),
          "logit_to_f32: 1.0, -2.5, 34 + 2^-19 -> 34.0, one LSB");
    {
        int ok = 1;
        for (int32_t v = -(40 << 19); v <= (40 << 19); v += 4099) {
            ok &= soc_v3_logit_to_f32(v) == (float) ldexp((double) v, -19); /* the correctly rounded value */
        }
        check(ok, "logit_to_f32 over +-40 equals the correctly rounded value");
    }
    /* 1/rms of a constant vector c: 1/sqrt(c^2 + eps) */
    int32_t x[SOC_ENG_DIM];
    for (int k = 0; k < 4; k++) {
        const double c = k == 0 ? 0.0 : k == 1 ? 1.0 : k == 2 ? 0.01 : 900.0;
        for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
            x[i] = soc_eng_x32_from_f32((float) c);
        }
        const double cx = soc_eng_x32_to_double(x[0]), want = 1.0 / sqrt(cx * cx + ldexp(SOC_ENG_EPS_U38, -38));
        const double got = ldexp((double) soc_eng_rms_inv(SOC_ENG_DIM, x), -SOC_ENG_INV_FRAC);
        char         what[96];
        snprintf(what, sizeof(what), "rms_inv of constant %g: %.9g, want %.9g", c, got, want);
        check(fabs(got - want) <= ldexp(1.0, -SOC_ENG_INV_FRAC) + want * 1e-9, what);
    }
    /* A16 from exact values matches soc_a16_from_f32 on values a float holds exactly */
    float        f[64];
    soc_eng_i128 v[64];
    uint8_t      r1[SOC_A16_RECORD_BYTES(64)], r2[SOC_A16_RECORD_BYTES(64)];
    unsigned     seed = 12345;
    int          same = 1;
    for (int n = 0; n < 2000; n++) {
        for (int i = 0; i < 64; i++) {
            seed      = seed * 1103515245u + 12345u;
            const int m = (int) (seed >> 8 & 0xFFFFF) - 0x80000, e = (int) (seed % 40) - 40 + (n % 7) * 6;
            f[i]      = ldexpf((float) m, e - 20);
            v[i]      = (soc_eng_i128) m;
            v[i]      = e - 20 + 40 >= 0 ? v[i] << (e - 20 + 40) : v[i];
            if (e - 20 + 40 < 0) {
                f[i] = ldexpf((float) m, -40);
            }
        }
        soc_a16_from_f32(64, f, r1);
        soc_a16_from_exact(64, v, -40, r2);
        same &= !memcmp(r1, r2, sizeof(r1));
    }
    check(same, "a16_from_exact == a16_from_f32 on exactly representable values (2,000 records)");
}

/* ---- stages against the reference ---- */
static uint32_t prompt_tokens(const char * run_dir) {
    char path[8192], line[8192];
    snprintf(path, sizeof(path), "%s/run.txt", run_dir);
    FILE *   f = fopen(path, "r");
    uint32_t n = 0;
    while (f && fgets(line, sizeof(line), f)) {
        sscanf(line, "prompt_tokens %u", &n);
    }
    if (f) {
        fclose(f);
    }
    return n;
}

/* Feeds every token of reference tensor `in` through RMSNorm with weights w; compares with `out`. */
static void stage_norm(err_t * e, const char * dir, const char * in, const char * out, const float * wf) {
    long    ni, no;
    float * x = load_ref(dir, in, &ni);
    float * y = load_ref(dir, out, &no);
    if (x && y && wf) {
        /* the last layer after attention covers only the last token in prompt processing */
        const long ntok = no / SOC_ENG_DIM, first = ni / SOC_ENG_DIM - ntok;
        uint32_t   w[SOC_ENG_DIM];
        for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
            w[i] = soc_eng_nw_from_f32(wf[i]);
        }
        for (long t = 0; t < ntok; t++) {
            int32_t xq[SOC_ENG_DIM];
            uint8_t rec[SOC_A16_RECORD_BYTES(SOC_ENG_DIM)];
            double  yo[SOC_ENG_DIM];
            for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
                xq[i] = soc_eng_x32_from_f32(x[(first + t) * SOC_ENG_DIM + i]);
            }
            soc_eng_rmsnorm_a16(SOC_ENG_DIM, xq, w, rec);
            for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
                yo[i] = soc_a16_value(SOC_ENG_DIM, rec, i);
            }
            err_add(e, y + t * SOC_ENG_DIM, yo, SOC_ENG_DIM);
        }
    }
    free(x);
    free(y);
}

static void stage_rope(err_t * e, int32_t table[SOC_ENG_CTX][SOC_ENG_PAIRS][2], const char * dir, const char * in,
                       const char * out, uint32_t pos0) {
    long    ni, no;
    float * x = load_ref(dir, in, &ni);
    float * y = load_ref(dir, out, &no);
    if (x && y && ni == no) {
        for (long t = 0; t < ni / SOC_ENG_DIM; t++) {
            int32_t q[SOC_ENG_DIM];
            double  qo[SOC_ENG_DIM];
            for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
                q[i] = soc_eng_x32_from_f32(x[t * SOC_ENG_DIM + i]);
            }
            soc_eng_rope(&table[0][0][0], pos0 + (uint32_t) t, q);
            for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
                qo[i] = soc_eng_x32_to_double(q[i]);
            }
            err_add(e, y + t * SOC_ENG_DIM, qo, SOC_ENG_DIM);
        }
    }
    free(x);
    free(y);
}

static int shape(const char * dir, const char * name, long ne[4]) {
    char path[8192], line[256], nm[128];
    snprintf(path, sizeof(path), "%s/ref/shapes.txt", dir);
    FILE * f = fopen(path, "r");
    int    found = 0;
    while (f && fgets(line, sizeof(line), f)) {
        long a, b, c, d;
        if (sscanf(line, "%127s %ld %ld %ld %ld", nm, &a, &b, &c, &d) == 5 && !strcmp(nm, name)) {
            ne[0] = a, ne[1] = b, ne[2] = c, ne[3] = d, found = 1;
        }
    }
    if (f) {
        fclose(f);
    }
    return found;
}

/* Attention of layer l: the KV cache from the reference's K (after RoPE) and V of every position, our
 * attention for each token the reference has kq_soft_max and kqv for; probabilities and outputs against
 * double precision from the same F32 inputs, and ggml's against the same. Decode: the prompt's K and V
 * (pp_dir) and then the token's own. */
static void stage_attention(err_t * po, err_t * pg, err_t * oo, err_t * og, const uint32_t * tab, const char * dir,
                            const char * pp_dir, int l) {
    char qn[32], kn[32], vn[32], sn[32], on[32];
    snprintf(qn, sizeof(qn), "Qcur-%d#3", l);
    snprintf(kn, sizeof(kn), "Kcur-%d#3", l);
    snprintf(vn, sizeof(vn), "Vcur-%d", l);
    snprintf(sn, sizeof(sn), "kq_soft_max-%d", l);
    snprintf(on, sizeof(on), "kqv-%d", l);
    long    nq, nk, nv, ns, no, nkp = 0, nvp = 0, sne[4], one[4];
    float * Q  = load_ref(dir, qn, &nq);
    float * K  = load_ref(dir, kn, &nk);
    float * V  = load_ref(dir, vn, &nv);
    float * SM = load_ref(dir, sn, &ns);
    float * O  = load_ref(dir, on, &no);
    float * KP = pp_dir ? load_ref(pp_dir, kn, &nkp) : NULL;
    float * VP = pp_dir ? load_ref(pp_dir, vn, &nvp) : NULL;
    if (Q && K && V && SM && O && shape(dir, sn, sne) && shape(dir, on, one) && (!pp_dir || (KP && VP))) {
        const long npre = nkp / SOC_ENG_DIM, ntok = nk / SOC_ENG_DIM, ncache = npre + ntok, nkv = sne[0];
        const long nq_tok = sne[1], first = ntok - nq_tok; /* tokens with softmax and output in the reference */
        float *    Kall = xmalloc(sizeof(float) * (size_t) ncache * SOC_ENG_DIM);
        float *    Vall = xmalloc(sizeof(float) * (size_t) ncache * SOC_ENG_DIM);
        if (pp_dir) {
            memcpy(Kall, KP, sizeof(float) * (size_t) nkp);
            memcpy(Vall, VP, sizeof(float) * (size_t) nvp);
        }
        memcpy(Kall + npre * SOC_ENG_DIM, K, sizeof(float) * (size_t) nk);
        memcpy(Vall + npre * SOC_ENG_DIM, V, sizeof(float) * (size_t) nv);
        uint8_t * kc = xmalloc((size_t) ncache * SOC_ENG_KV_BYTES);
        uint8_t * vc = xmalloc((size_t) ncache * SOC_ENG_KV_BYTES);
        for (long t = 0; t < ncache; t++) {
            int32_t xk[SOC_ENG_DIM], xv[SOC_ENG_DIM];
            for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
                xk[i] = soc_eng_x32_from_f32(Kall[t * SOC_ENG_DIM + i]);
                xv[i] = soc_eng_x32_from_f32(Vall[t * SOC_ENG_DIM + i]);
            }
            soc_eng_kv_record(xk, kc + t * SOC_ENG_KV_BYTES);
            soc_eng_kv_record(xv, vc + t * SOC_ENG_KV_BYTES);
        }
        uint32_t * pr = xmalloc(sizeof(uint32_t) * SOC_ENG_HEADS * SOC_ENG_CTX);
        for (long j = 0; j < nq_tok; j++) {
            const long t = first + j, n = npre + t + 1; /* causal: positions 0 .. own */
            int32_t    q[SOC_ENG_DIM], out[SOC_ENG_DIM];
            uint64_t   S[SOC_ENG_HEADS];
            for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
                q[i] = soc_eng_x32_from_f32(Q[t * SOC_ENG_DIM + i]);
            }
            soc_eng_attention(tab, q, kc, vc, (uint32_t) n, out, pr, S);
            for (uint32_t h = 0; h < SOC_ENG_HEADS; h++) {
                double sd[SOC_ENG_CTX], pd[SOC_ENG_CTX], po_[SOC_ENG_CTX], pgg[SOC_ENG_CTX], mx = -1e300, sum = 0;
                for (long u = 0; u < n; u++) {
                    double dot = 0;
                    for (uint32_t d = 0; d < SOC_ENG_HEAD; d++) {
                        dot += (double) Q[t * SOC_ENG_DIM + SOC_ENG_HEAD * h + d] * (double) Kall[u * SOC_ENG_DIM + SOC_ENG_HEAD * h + d];
                    }
                    sd[u] = dot / sqrt((double) SOC_ENG_HEAD);
                    mx    = fmax(mx, sd[u]);
                }
                for (long u = 0; u < n; u++) {
                    pd[u] = exp(sd[u] - mx);
                    sum += pd[u];
                }
                for (long u = 0; u < n; u++) {
                    pd[u] /= sum;
                    po_[u] = (double) pr[h * n + u] / (double) S[h];
                    pgg[u] = SM[(h * nq_tok + j) * nkv + u];
                }
                err_add_d(po, pd, po_, (uint32_t) n, (uint32_t) n);
                err_add_d(pg, pd, pgg, (uint32_t) n, (uint32_t) n);
                double od[SOC_ENG_HEAD], oours[SOC_ENG_HEAD], ogg[SOC_ENG_HEAD];
                for (uint32_t d = 0; d < SOC_ENG_HEAD; d++) {
                    od[d] = 0;
                    for (long u = 0; u < n; u++) {
                        od[d] += pd[u] * (double) Vall[u * SOC_ENG_DIM + SOC_ENG_HEAD * h + d];
                    }
                    oours[d] = soc_eng_x32_to_double(out[SOC_ENG_HEAD * h + d]);
                    ogg[d]   = O[(h * one[1] + j) * one[0] + d];
                }
                err_add_d(oo, od, oours, SOC_ENG_HEAD, SOC_ENG_HEAD);
                err_add_d(og, od, ogg, SOC_ENG_HEAD, SOC_ENG_HEAD);
            }
        }
        free(pr);
        free(kc);
        free(vc);
        free(Kall);
        free(Vall);
    } else {
        printf("FAIL attention layer %d in %s: reference tensors missing\n", l, dir);
        g_fail++;
    }
    free(Q), free(K), free(V), free(SM), free(O), free(KP), free(VP);
}

/* SwiGLU of layer l: the reference's gate and up projections in, against double silu(g) u from the same
 * F32 inputs. The output is A16 (the down projection's input), so the criterion is the A16 step, as for
 * RMSNorm; the Q8_0 column is what the CPU path's down projection gets. */
static void stage_swiglu(err_t * lu, const uint32_t * sig_table, const char * dir, int l) {
    char gn[32], un[32], sn[32];
    snprintf(gn, sizeof(gn), "ffn_gate-%d", l);
    snprintf(un, sizeof(un), "ffn_up-%d", l);
    snprintf(sn, sizeof(sn), "ffn_swiglu-%d", l);
    long    ng, nu, ns;
    float * G = load_ref(dir, gn, &ng);
    float * U = load_ref(dir, un, &nu);
    float * W = load_ref(dir, sn, &ns);
    if (G && U && W && ng == nu && nu == ns) {
        for (long t = 0; t < ng / SOC_ENG_FFN; t++) {
            int32_t g[SOC_ENG_FFN], u[SOC_ENG_FFN];
            double  d[SOC_ENG_FFN], ol[SOC_ENG_FFN];
            uint8_t rl[SOC_A16_RECORD_BYTES(SOC_ENG_FFN)];
            for (uint32_t i = 0; i < SOC_ENG_FFN; i++) {
                const double gf = G[t * SOC_ENG_FFN + i], uf = U[t * SOC_ENG_FFN + i];
                g[i]            = soc_eng_x32_from_f32((float) gf);
                u[i]            = soc_eng_x32_from_f32((float) uf);
                d[i]            = gf / (1.0 + exp(-gf)) * uf;
            }
            soc_eng_swiglu_a16(SOC_ENG_FFN, g, u, sig_table, rl);
            for (uint32_t i = 0; i < SOC_ENG_FFN; i++) {
                ol[i] = soc_a16_value(SOC_ENG_FFN, rl, i);
            }
            err_add_d(lu, d, ol, SOC_ENG_FFN, 32);
        }
    } else {
        printf("FAIL SwiGLU layer %d in %s: reference tensors missing\n", l, dir);
        g_fail++;
    }
    free(G), free(U), free(W);
}

/* ---- the double-precision forward pass (the exact reference for the full pass) ---- */
typedef struct {
    uint32_t layers;
    double * wq[SOC_ENG_MAX_LAYERS], *wk[SOC_ENG_MAX_LAYERS], *wv[SOC_ENG_MAX_LAYERS], *wo[SOC_ENG_MAX_LAYERS];
    double * wg[SOC_ENG_MAX_LAYERS], *wu[SOC_ENG_MAX_LAYERS], *wd[SOC_ENG_MAX_LAYERS];
    double   an[SOC_ENG_MAX_LAYERS][SOC_ENG_DIM], fn[SOC_ENG_MAX_LAYERS][SOC_ENG_DIM], on[SOC_ENG_DIM];
    double * embd, *wout;
    double * K[SOC_ENG_MAX_LAYERS], *V[SOC_ENG_MAX_LAYERS]; /* SOC_ENG_CTX x SOC_ENG_DIM */
} dmodel;

static void dmatvec(const double * w, uint32_t rows, uint32_t cols, const double * x, double * y) {
    for (uint32_t r = 0; r < rows; r++) {
        double s = 0;
        for (uint32_t c = 0; c < cols; c++) {
            s += w[(size_t) r * cols + c] * x[c];
        }
        y[r] = s;
    }
}

static void dnorm(const double * x, const double * w, double * y) {
    double ss = 0;
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        ss += x[i] * x[i];
    }
    const double r = 1.0 / sqrt(ss / SOC_ENG_DIM + (double) 9.999999747378752e-06f);
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        y[i] = x[i] * r * w[i];
    }
}

static void drope(double * x, uint32_t pos) {
    for (uint32_t h = 0; h < SOC_ENG_HEADS; h++) {
        for (uint32_t i = 0; i < SOC_ENG_PAIRS; i++) {
            const double th = pos * pow(SOC_ENG_ROPE_BASE, -2.0 * i / SOC_ENG_HEAD), c = cos(th), s = sin(th);
            double *     q  = x + SOC_ENG_HEAD * h + 2 * i;
            const double a = q[0], b = q[1];
            q[0] = a * c - b * s;
            q[1] = a * s + b * c;
        }
    }
}

static void dforward(dmodel * m, uint32_t token, uint32_t pos, double * logits, double * trace) {
    double x[SOC_ENG_DIM], a[SOC_ENG_DIM], q[SOC_ENG_DIM], o[SOC_ENG_DIM], d[SOC_ENG_DIM], g[SOC_ENG_FFN], u[SOC_ENG_FFN];
    memcpy(x, m->embd + (size_t) token * SOC_ENG_DIM, sizeof(x));
    for (uint32_t l = 0; l < m->layers; l++) {
        double * K = m->K[l] + (size_t) pos * SOC_ENG_DIM, *V = m->V[l] + (size_t) pos * SOC_ENG_DIM;
        dnorm(x, m->an[l], a);
        dmatvec(m->wq[l], SOC_ENG_DIM, SOC_ENG_DIM, a, q);
        dmatvec(m->wk[l], SOC_ENG_DIM, SOC_ENG_DIM, a, K);
        dmatvec(m->wv[l], SOC_ENG_DIM, SOC_ENG_DIM, a, V);
        drope(q, pos);
        drope(K, pos);
        for (uint32_t h = 0; h < SOC_ENG_HEADS; h++) {
            double sc[SOC_ENG_CTX], mx = -1e300, sum = 0;
            for (uint32_t t = 0; t <= pos; t++) {
                double dot = 0;
                for (uint32_t e = 0; e < SOC_ENG_HEAD; e++) {
                    dot += q[SOC_ENG_HEAD * h + e] * m->K[l][(size_t) t * SOC_ENG_DIM + SOC_ENG_HEAD * h + e];
                }
                sc[t] = dot / sqrt((double) SOC_ENG_HEAD);
                mx    = fmax(mx, sc[t]);
            }
            for (uint32_t t = 0; t <= pos; t++) {
                sc[t] = exp(sc[t] - mx);
                sum += sc[t];
            }
            for (uint32_t e = 0; e < SOC_ENG_HEAD; e++) {
                double acc = 0;
                for (uint32_t t = 0; t <= pos; t++) {
                    acc += sc[t] * m->V[l][(size_t) t * SOC_ENG_DIM + SOC_ENG_HEAD * h + e];
                }
                o[SOC_ENG_HEAD * h + e] = acc / sum;
            }
        }
        dmatvec(m->wo[l], SOC_ENG_DIM, SOC_ENG_DIM, o, d);
        for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
            x[i] += d[i];
        }
        dnorm(x, m->fn[l], a);
        dmatvec(m->wg[l], SOC_ENG_FFN, SOC_ENG_DIM, a, g);
        dmatvec(m->wu[l], SOC_ENG_FFN, SOC_ENG_DIM, a, u);
        for (uint32_t i = 0; i < SOC_ENG_FFN; i++) {
            g[i] = g[i] / (1.0 + exp(-g[i])) * u[i];
        }
        dmatvec(m->wd[l], SOC_ENG_DIM, SOC_ENG_FFN, g, d);
        for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
            x[i] += d[i];
        }
        memcpy(trace + (size_t) l * SOC_ENG_DIM, x, sizeof(x));
    }
    dnorm(x, m->on, a);
    dmatvec(m->wout, SOC_ENG_VOCAB, SOC_ENG_DIM, a, logits);
}

static uint32_t argmax_d(const double * v, uint32_t n) {
    uint32_t b = 0;
    for (uint32_t i = 1; i < n; i++) {
        b = v[i] > v[b] ? i : b;
    }
    return b;
}

static uint32_t run_tokens(const char * run_dir, uint32_t * tok, uint32_t max, uint32_t * generated) {
    char path[8192];
    snprintf(path, sizeof(path), "%s/run.txt", run_dir);
    FILE *   f = fopen(path, "r");
    char *   line = NULL;
    size_t   cap  = 0;
    uint32_t n    = 0;
    *generated    = UINT32_MAX;
    while (f && getline(&line, &cap, f) > 0) {
        if (!strncmp(line, "tokens ", 7)) {
            char * p = line + 7, *e;
            for (unsigned long v; n < max && (v = strtoul(p, &e, 10), e != p); p = e) {
                tok[n++] = (uint32_t) v;
            }
        }
        sscanf(line, "generated %u", generated);
    }
    free(line);
    if (f) {
        fclose(f);
    }
    return n;
}

/* Full pass of one model on every prompt. */
static void full_pass(const char * golden, const char * model_dir, const char * model) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s.gguf", model_dir, model);
    static gguf_tensor ts[64];
    const int          nt = gguf_all(path, ts, 64);
    if (nt <= 0) {
        printf("FAIL cannot read %s\n", path);
        g_fail++;
        return;
    }
    static soc_eng_model M;
    static dmodel        D;
    static soc_eng_tables T;
    soc_eng_tables_init(&T);
    memset(&M, 0, sizeof(M));
    memset(&D, 0, sizeof(D));
    const gguf_tensor * embd = tensor(ts, nt, "token_embd.weight");
    M.fmt                    = embd->type;
    M.embd                   = pack_matrix(embd);
    M.wout                   = pack_matrix(tensor(ts, nt, "output.weight"));
    D.embd                   = dequant_matrix(embd);
    D.wout                   = dequant_matrix(tensor(ts, nt, "output.weight"));
    const float * on         = (const float *) (const void *) tensor(ts, nt, "output_norm.weight")->data;
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        M.out_norm[i] = soc_eng_nw_from_f32(on[i]);
        D.on[i]       = on[i];
    }
    for (uint32_t l = 0; l < SOC_ENG_MAX_LAYERS; l++) {
        char n[64];
        snprintf(n, sizeof(n), "blk.%u.attn_q.weight", l);
        if (!tensor(ts, nt, n)) {
            break;
        }
        M.layers = D.layers = l + 1;
        static const char * const mats[] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" };
        const uint8_t **          mp[]   = { &M.layer[l].wq, &M.layer[l].wk, &M.layer[l].wv, &M.layer[l].wo,
                                             &M.layer[l].wgate, &M.layer[l].wup, &M.layer[l].wdown };
        double **                 dp[]   = { &D.wq[l], &D.wk[l], &D.wv[l], &D.wo[l], &D.wg[l], &D.wu[l], &D.wd[l] };
        for (int k = 0; k < 7; k++) {
            snprintf(n, sizeof(n), "blk.%u.%s.weight", l, mats[k]);
            *mp[k] = pack_matrix(tensor(ts, nt, n));
            *dp[k] = dequant_matrix(tensor(ts, nt, n));
        }
        snprintf(n, sizeof(n), "blk.%u.attn_norm.weight", l);
        const float * an = (const float *) (const void *) tensor(ts, nt, n)->data;
        snprintf(n, sizeof(n), "blk.%u.ffn_norm.weight", l);
        const float * fn = (const float *) (const void *) tensor(ts, nt, n)->data;
        for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
            M.layer[l].attn_norm[i] = soc_eng_nw_from_f32(an[i]);
            M.layer[l].ffn_norm[i]  = soc_eng_nw_from_f32(fn[i]);
            D.an[l][i]              = an[i];
            D.fn[l][i]              = fn[i];
        }
    }
    /* The pass runs from the model image (INTERFACE.md 11.6), built and parsed as the HAL and the engine do. */
    const uint32_t design = M.fmt == SOC_FMT_Q4_0 ? SOC_V3_DESIGN_A16Q4 : SOC_V3_DESIGN_A16Q8;
    const size_t   isz    = soc_eng_image_bytes(M.fmt, M.layers, SOC_ENG_VOCAB);
    uint8_t *      image  = xmalloc(isz);
    static soc_eng_model MI;
    uint32_t       vocab  = 0;
    {
        char what[160];
        snprintf(what, sizeof(what), "%s model image: %zu bytes, built and parsed", model, isz);
        check(soc_eng_build_image(&M, design, SOC_ENG_VOCAB, image, isz) == isz &&
                  soc_eng_parse_image(image, isz, design, &MI, &vocab) == SOC_ACCEL_OK && vocab == SOC_ENG_VOCAB &&
                  MI.layers == M.layers && !memcmp(MI.out_norm, M.out_norm, sizeof(M.out_norm)) &&
                  !memcmp(MI.layer[0].attn_norm, M.layer[0].attn_norm, sizeof(M.layer[0].attn_norm)),
              what);
        printf("%s\n", what);
        /* every header check: each corruption alone must give ERR_MODEL */
        static const struct {
            size_t   off;
            uint32_t val;
            const char * what;
        } bad[] = {
            { 0, 0x4C444F4Du, "magic" },
            { offsetof(soc_v3_model_header, version), 2, "version" },
            { offsetof(soc_v3_model_header, design), 3, "design" },
            { offsetof(soc_v3_model_header, fmt), 0, "fmt" },
            { offsetof(soc_v3_model_header, layers), 0, "layers 0" },
            { offsetof(soc_v3_model_header, layers), SOC_V3_MAX_LAYERS + 1, "layers 7" },
            { offsetof(soc_v3_model_header, dim), 256, "dim" },
            { offsetof(soc_v3_model_header, ffn), 512, "ffn" },
            { offsetof(soc_v3_model_header, heads), 8, "heads" },
            { offsetof(soc_v3_model_header, head), 32, "head" },
            { offsetof(soc_v3_model_header, ctx), 1024, "ctx" },
            { offsetof(soc_v3_model_header, vocab), SOC_V3_VOCAB + 1, "vocab" },
            { offsetof(soc_v3_model_header, eps_u38), 1, "eps" },
            { offsetof(soc_v3_model_header, image_bytes), 0xFFFFFFF0u, "image_bytes past the buffer" },
            { offsetof(soc_v3_model_header, wout), 8, "wout inside the header" },
            { offsetof(soc_v3_model_header, layer) + 4 * SOC_V3_WQ, 0x10008u, "wq unaligned" },
            { offsetof(soc_v3_model_header, layer) + 4 * SOC_V3_WDOWN, 0xFFFFFF00u, "wdown outside the image" },
            { offsetof(soc_v3_model_header, layer) + 4 * (SOC_V3_LAYER_BLOCKS * (SOC_V3_MAX_LAYERS - 1)), 512, "an unused layer's offset" },
            { offsetof(soc_v3_model_header, reserved), 1, "reserved" },
        };
        int all = 1;
        for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
            uint8_t saved[4];
            memcpy(saved, image + bad[i].off, 4);
            memcpy(image + bad[i].off, &bad[i].val, 4);
            soc_eng_model junk;
            uint32_t      vj;
            const uint32_t rc = soc_eng_parse_image(image, isz, design, &junk, &vj);
            if (rc != SOC_ACCEL_ERR_MODEL) {
                printf("FAIL header check: %s gave %u\n", bad[i].what, rc);
                all = 0;
            }
            memcpy(image + bad[i].off, saved, 4);
        }
        soc_eng_model junk;
        uint32_t      vj;
        all &= soc_eng_parse_image(image, isz - 1, design, &junk, &vj) == SOC_ACCEL_ERR_MODEL; /* buffer shorter than image */
        all &= soc_eng_parse_image(image, isz, design == SOC_V3_DESIGN_A16Q4 ? SOC_V3_DESIGN_A16Q8 : SOC_V3_DESIGN_A16Q4,
                                   &junk, &vj) == SOC_ACCEL_ERR_MODEL; /* the other design's core */
        snprintf(what, sizeof(what), "%s model image: 21 corrupted headers each give ERR_MODEL", model);
        check(all && soc_eng_parse_image(image, isz, design, &junk, &vj) == SOC_ACCEL_OK, what);
        printf("%s\n", what);
    }
    soc_eng_kv kv;
    for (uint32_t l = 0; l < M.layers; l++) {
        kv.k[l] = xmalloc((size_t) SOC_ENG_CTX * SOC_ENG_KV_BYTES);
        kv.v[l] = xmalloc((size_t) SOC_ENG_CTX * SOC_ENG_KV_BYTES);
        D.K[l]  = xmalloc(sizeof(double) * SOC_ENG_CTX * SOC_ENG_DIM);
        D.V[l]  = xmalloc(sizeof(double) * SOC_ENG_CTX * SOC_ENG_DIM);
    }
    static const char * const prompts[] = { "hellaswag", "arc_easy", "ifeval" };
    err_t lo = { 0 }, lg = { 0 }, xo = { 0 }, xg = { 0 };
    for (int p = 0; p < 3; p++) {
        char run[2048];
        snprintf(run, sizeof(run), "%s/%s/%s", golden, model, prompts[p]);
        uint32_t       tok[SOC_ENG_CTX], gen;
        const uint32_t np = run_tokens(run, tok, SOC_ENG_CTX - 1, &gen);
        tok[np]           = gen;
        for (int ph = 0; ph < 2; ph++) {
            char dir[3072];
            snprintf(dir, sizeof(dir), "%s/%s", run, ph ? "dec0" : "pp");
            long    nref[3] = { 0 }, nlog = 0;
            float * lref[3];
            for (int l = 0; l < 3; l++) {
                char nm[32];
                snprintf(nm, sizeof(nm), "l_out-%d", l);
                lref[l] = load_ref(dir, nm, &nref[l]);
            }
            float * logit_ref = load_ref(dir, "result_output", &nlog);
            const uint32_t first = ph ? np : 0, last = ph ? np : np - 1;
            int32_t        logits[SOC_ENG_VOCAB], trace[SOC_ENG_MAX_LAYERS * SOC_ENG_DIM];
            double         dl[SOC_ENG_VOCAB], dt[SOC_ENG_MAX_LAYERS * SOC_ENG_DIM];
            for (uint32_t pos = first; pos <= last; pos++) {
                soc_eng_forward(&MI, &T, &kv, tok[pos], pos, logits, trace);
                dforward(&D, tok[pos], pos, dl, dt);
                /* residuals: the reference holds every token for layers 0 and 1 and only the last for layer 2 */
                for (int l = 0; l < 3 && l < (int) M.layers; l++) {
                    const long ntok = nref[l] / SOC_ENG_DIM, t = (long) (pos - first) - ((long) (last - first + 1) - ntok);
                    if (!lref[l] || t < 0 || t >= ntok) {
                        continue;
                    }
                    double ours[SOC_ENG_DIM], gg[SOC_ENG_DIM];
                    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
                        ours[i] = soc_eng_x32_to_double(trace[l * SOC_ENG_DIM + i]);
                        gg[i]   = lref[l][t * SOC_ENG_DIM + i];
                    }
                    err_add_d(&xo, dt + l * SOC_ENG_DIM, ours, SOC_ENG_DIM, 32);
                    err_add_d(&xg, dt + l * SOC_ENG_DIM, gg, SOC_ENG_DIM, 32);
                }
            }
            if (logit_ref && nlog == SOC_ENG_VOCAB) {
                double ours[SOC_ENG_VOCAB], gg[SOC_ENG_VOCAB];
                for (uint32_t i = 0; i < SOC_ENG_VOCAB; i++) {
                    ours[i] = soc_eng_x32_to_double(logits[i]);
                    gg[i]   = logit_ref[i];
                }
                err_add_d(&lo, dl, ours, SOC_ENG_VOCAB, 32);
                err_add_d(&lg, dl, gg, SOC_ENG_VOCAB, 32);
                const uint32_t ao = argmax_d(ours, SOC_ENG_VOCAB), ag = argmax_d(gg, SOC_ENG_VOCAB), ad = argmax_d(dl, SOC_ENG_VOCAB);
                char           what[256];
                snprintf(what, sizeof(what), "%s %s %s: top token ours %u, ggml %u, double %u%s", model, prompts[p],
                         ph ? "decode" : "prompt", ao, ag, ad, ph ? "" : " (generated)");
                printf("%s%s\n", what, ph ? "" : (ao == gen ? "" : " MISMATCH"));
                /* the generated token after the prompt; after the decode step, the exact (double) answer */
                check(ph ? ao == ad : ao == gen, what);
            }
            for (int l = 0; l < 3; l++) {
                free(lref[l]);
            }
            free(logit_ref);
        }
    }
    char what[128];
    snprintf(what, sizeof(what), "%s full pass: residuals", model);
    err_pair_report_tol(what, &xo, &xg, 1e-3);
    snprintf(what, sizeof(what), "%s full pass: logits", model);
    err_pair_report_tol(what, &lo, &lg, 1e-3);
    for (uint32_t l = 0; l < M.layers; l++) {
        free(kv.k[l]), free(kv.v[l]), free(D.K[l]), free(D.V[l]);
        free((void *) M.layer[l].wq), free((void *) M.layer[l].wk), free((void *) M.layer[l].wv), free((void *) M.layer[l].wo);
        free((void *) M.layer[l].wgate), free((void *) M.layer[l].wup), free((void *) M.layer[l].wdown);
        free(D.wq[l]), free(D.wk[l]), free(D.wv[l]), free(D.wo[l]), free(D.wg[l]), free(D.wu[l]), free(D.wd[l]);
    }
    free((void *) M.embd), free((void *) M.wout), free(D.embd), free(D.wout), free(image);
    for (int i = 0; i < nt; i++) {
        free(ts[i].data);
    }
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s GOLDEN_DIR MODEL_DIR\n", argv[0]);
        return 2;
    }
    unit_checks();
    printf("unit checks: %ld, %ld failed\n", g_checks, g_fail);
    static int32_t table[SOC_ENG_CTX][SOC_ENG_PAIRS][2];
    soc_eng_rope_table(table);
    static uint32_t exp2_table[1u << SOC_ENG_EXP_BITS];
    soc_eng_exp2_table(exp2_table);
    static uint32_t sig_table[SOC_ENG_SIG_N + 1];
    soc_eng_sigmoid_table(sig_table);
    /* sigmoid against double over +-20, every 997th X32 value: bound 2.5e-7 (interpolation h^2/8 max|s''|
     * = 1.8e-7 with h = 2^-8, plus the table's and the interpolation's roundings, 2^-25 each) */
    {
        double wl = 0;
        for (int32_t g = -(20 << 19); g <= (20 << 19); g += 997) {
            const double sd = 1.0 / (1.0 + exp(-soc_eng_x32_to_double(g)));
            wl              = fmax(wl, fabs(ldexp((double) soc_eng_sigmoid_lut(sig_table, g), -24) - sd));
        }
        char what[96];
        snprintf(what, sizeof(what), "sigmoid table over +-20: worst abs error %.2e (bound 2.5e-7)", wl);
        printf("%s\n", what);
        check(wl <= 2.5e-7, what);
    }
    static const char * const models[] = { "accel-lm-5M-Q8_0", "accel-lm-5M-QAT-Q4_0" };
    static const char * const prompts[] = { "hellaswag", "arc_easy", "ifeval" };
    for (int m = 0; m < 2; m++) {
        char       path[4096];
        f32_tensor nw[16];
        snprintf(path, sizeof(path), "%s/%s.gguf", argv[2], models[m]);
        const int nn = gguf_f32(path, nw, 16);
        if (nn < 7) {
            printf("FAIL cannot read the norm weights of %s\n", path);
            g_fail++;
            continue;
        }
        err_t norm = { 0 }, fnorm = { 0 }, rq = { 0 }, rk = { 0 }, apo = { 0 }, apg = { 0 }, aoo = { 0 }, aog = { 0 };
        err_t swl = { 0 };
        for (int p = 0; p < 3; p++) {
            char run[2048];
            snprintf(run, sizeof(run), "%s/%s/%s", argv[1], models[m], prompts[p]);
            const uint32_t np = prompt_tokens(run);
            for (int ph = 0; ph < 2; ph++) {
                char dir[3072];
                snprintf(dir, sizeof(dir), "%s/%s", run, ph ? "dec0" : "pp");
                for (int l = 0; l < 3; l++) {
                    char in[64], out[64], wn[64];
                    if (l > 0) { /* layer 0's input is the embedding, not dumped */
                        snprintf(in, sizeof(in), "l_out-%d", l - 1);
                        snprintf(out, sizeof(out), "attn_norm-%d", l);
                        snprintf(wn, sizeof(wn), "blk.%d.attn_norm.weight", l);
                        stage_norm(&norm, dir, in, out, find(nw, nn, wn));
                    }
                    snprintf(in, sizeof(in), "ffn_inp-%d", l);
                    snprintf(out, sizeof(out), "ffn_norm-%d", l);
                    snprintf(wn, sizeof(wn), "blk.%d.ffn_norm.weight", l);
                    stage_norm(&norm, dir, in, out, find(nw, nn, wn));
                    snprintf(in, sizeof(in), "Qcur-%d#2", l);
                    snprintf(out, sizeof(out), "Qcur-%d#3", l);
                    stage_rope(&rq, table, dir, in, out, ph ? np : 0);
                    snprintf(in, sizeof(in), "Kcur-%d#2", l);
                    snprintf(out, sizeof(out), "Kcur-%d#3", l);
                    stage_rope(&rk, table, dir, in, out, ph ? np : 0);
                    char pp_dir[3072];
                    snprintf(pp_dir, sizeof(pp_dir), "%s/pp", run);
                    stage_attention(&apo, &apg, &aoo, &aog, exp2_table, dir, ph ? pp_dir : NULL, l);
                    stage_swiglu(&swl, sig_table, dir, l);
                }
                stage_norm(&fnorm, dir, "l_out-2", "result_norm", find(nw, nn, "output_norm.weight"));
            }
        }
        /* Criteria. Norm: the output is A16, whose rounding alone is up to half a step, 2^-15 of the block's
         * maximum; allow one step (2^-14), and a relative RMS of 1e-4. RoPE: X32 output and an int18 table
         * (2^-16), against ggml's float angles; worst 1e-4 of the block maximum, relative RMS 1e-5. */
        char what[128];
        snprintf(what, sizeof(what), "%s RMSNorm (layers)", models[m]);
        err_report(what, &norm, 1e-4, ldexp(1.0, -14));
        snprintf(what, sizeof(what), "%s RMSNorm (output)", models[m]);
        err_report(what, &fnorm, 1e-4, ldexp(1.0, -14));
        snprintf(what, sizeof(what), "%s RoPE Q", models[m]);
        err_report(what, &rq, 1e-5, 1e-4);
        snprintf(what, sizeof(what), "%s RoPE K", models[m]);
        err_report(what, &rk, 1e-5, 1e-4);
        snprintf(what, sizeof(what), "%s softmax", models[m]);
        err_pair_report(what, &apo, &apg);
        snprintf(what, sizeof(what), "%s attention output", models[m]);
        err_pair_report(what, &aoo, &aog);
        snprintf(what, sizeof(what), "%s SwiGLU", models[m]);
        err_report(what, &swl, 1e-4, ldexp(1.0, -14));
        for (int i = 0; i < nn; i++) {
            free(nw[i].data);
        }
    }
    for (int m = 0; m < 2; m++) {
        full_pass(argv[1], argv[2], models[m]);
    }
    printf("%ld checks, %ld failed\nRESULT: %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
