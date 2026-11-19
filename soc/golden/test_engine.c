/* Stage tests of the engine golden model (engine.h, #81 Part B) against #104's whole-model reference
 * tensors (ggml, F32): each stage fed the reference's own input, its output compared with the
 * reference's output. Unit checks first (rounding, A16 from exact values, the rsqrt).
 *
 *   test_engine GOLDEN_DIR MODEL_DIR
 *     GOLDEN_DIR  #104's download: <model>/<prompt>/{pp,dec0}/ref/<tensor>.f32, shapes.txt, ../run.txt
 *     MODEL_DIR   the GGUF files (<model>.gguf): the F32 norm weights
 *
 * Errors are relative RMS (|ours - ref| / |ref| over the tensor) and the largest error per element in
 * units of the reference block's maximum. Next to each: the same measures for ggml's own Q8_0
 * quantization of the reference (what the CPU path's activations lose), as a yardstick. */
#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"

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
            soc_eng_rope(table, pos0 + (uint32_t) t, q);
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
    printf("%ld checks, %ld failed\nRESULT: %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
