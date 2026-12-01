/* #119: soc_eng_model_from_gguf's norm rescale, on synthetic models (no files needed).
 *
 * The engine's norm weights are 24-bit fixed point with 21 fraction bits, so a weight above (2^24 - 1) x 2^-21
 * (just under 8) does not fit. soc_eng_model_from_gguf divides such a norm vector by the smallest power of two
 * 2^k that fits and multiplies the FP16 block scales of the matrices that read the normalized vector by 2^k.
 * Checks:
 *   1. model A (norm weights up to ~20, three vectors out of range) and model B (the same model with each of those
 *      vectors already divided by its 2^k and the matrices' scales multiplied by 2^k in the file) give
 *      byte-identical model images; B, in range, is not rescaled;
 *   2. an FP16 subnormal block scale is multiplied exactly;
 *   3. a negative norm weight, and a rescale that would overflow an FP16 scale, are refused with -2.
 *   make -C soc/golden check-model-gguf */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"
#include "gemv_q8_0.h"
#include "model_gguf.h"
#include "soc_accel_v3.h"

static int g_checks, g_fail;

static void check(int ok, const char * what) {
    g_checks++;
    if (!ok) {
        g_fail++;
    }
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

static uint32_t rng = 12345u;
static uint32_t rnd(void) {
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

#define LAYERS 2
#define NT     (3 + 9 * LAYERS)

typedef struct {
    soc_gguf_tensor t[NT];
    int             n;
} model_t;

static soc_gguf_tensor * add(model_t * m, const char * name, uint32_t type, uint64_t cols, uint64_t rows) {
    soc_gguf_tensor * t = &m->t[m->n++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type  = type;
    t->ne[0] = cols;
    t->ne[1] = rows;
    t->ne[2] = t->ne[3] = 1;
    t->data  = calloc(type == 0 ? cols * rows * 4 : cols * rows / 32 * 18, 1);
    return t;
}

/* A Q4_0 matrix: random nibbles, block scales with FP16 exponent fields in 8 .. 14 (so dividing by up to 2^4 stays
 * normal and exact). */
static void fill_q4(soc_gguf_tensor * t) {
    const uint64_t nblk = t->ne[0] * t->ne[1] / 32;
    for (uint64_t b = 0; b < nblk; b++) {
        uint8_t *      p = t->data + b * 18;
        const uint16_t h = (uint16_t) ((rnd() & 1u) << 15 | (8u + rnd() % 7u) << 10 | (rnd() & 0x3FFu));
        p[0]             = (uint8_t) h;
        p[1]             = (uint8_t) (h >> 8);
        for (int j = 0; j < 16; j++) {
            p[2 + j] = (uint8_t) rnd();
        }
    }
}

/* x 2^-k on every block scale (exponent field - k; fill_q4's exponents keep this exact). */
static void div_scales(soc_gguf_tensor * t, int k) {
    const uint64_t nblk = t->ne[0] * t->ne[1] / 32;
    for (uint64_t b = 0; b < nblk; b++) {
        uint8_t * p = t->data + b * 18;
        uint16_t  h = (uint16_t) (p[0] | p[1] << 8);
        h           = (uint16_t) (h - (uint16_t) (k << 10));
        p[0]        = (uint8_t) h;
        p[1]        = (uint8_t) (h >> 8);
    }
}

static soc_gguf_tensor * find(model_t * m, const char * name) {
    return (soc_gguf_tensor *) soc_gguf_find(m->t, m->n, name);
}

/* Model B: in range. Norm weights in 0.05 .. 7.5, except the three vectors that model A will push out of range. */
static void build(model_t * m) {
    m->n = 0;
    fill_q4(add(m, "token_embd.weight", SOC_FMT_Q4_0, SOC_ENG_DIM, SOC_ENG_VOCAB));
    fill_q4(add(m, "output.weight", SOC_FMT_Q4_0, SOC_ENG_DIM, SOC_ENG_VOCAB));
    add(m, "output_norm.weight", 0, SOC_ENG_DIM, 1);
    static const char * const mats[] = { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" };
    for (int l = 0; l < LAYERS; l++) {
        char nm[64];
        for (int k = 0; k < 7; k++) {
            snprintf(nm, sizeof(nm), "blk.%d.%s.weight", l, mats[k]);
            const int down = k == 6, ffn = k == 4 || k == 5;
            fill_q4(add(m, nm, SOC_FMT_Q4_0, down ? SOC_ENG_FFN : SOC_ENG_DIM, ffn ? SOC_ENG_FFN : SOC_ENG_DIM));
        }
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        add(m, nm, 0, SOC_ENG_DIM, 1);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
        add(m, nm, 0, SOC_ENG_DIM, 1);
    }
    for (int i = 0; i < m->n; i++) {
        if (m->t[i].type == 0) {
            float * w = (float *) (void *) m->t[i].data;
            for (uint32_t j = 0; j < SOC_ENG_DIM; j++) {
                w[j] = 0.05f + (float) (rnd() % 7450u) / 1000.0f;
            }
        }
    }
}

static void copy(model_t * dst, const model_t * src) {
    dst->n = src->n;
    for (int i = 0; i < src->n; i++) {
        dst->t[i] = src->t[i];
        const size_t nb = src->t[i].type == 0 ? src->t[i].ne[0] * 4 : src->t[i].ne[0] * src->t[i].ne[1] / 32 * 18;
        dst->t[i].data  = malloc(nb);
        memcpy(dst->t[i].data, src->t[i].data, nb);
    }
}

/* Model A from B: norm vector `norm` x 2^k, and each matrix in `mats` (NULL-terminated) x 2^-k. Same function. */
static void push(model_t * a, const char * norm, int k, const char * const * mats) {
    float * w = (float *) (void *) find(a, norm)->data;
    for (uint32_t j = 0; j < SOC_ENG_DIM; j++) {
        w[j] *= (float) (1 << k);
    }
    for (; *mats; mats++) {
        div_scales(find(a, *mats), k);
    }
}

static uint8_t * image_of(const model_t * m, int * rc, uint32_t * rescaled, size_t * isz) {
    soc_eng_model M;
    *rc = soc_eng_model_from_gguf_ex(m->t, m->n, &M, rescaled);
    if (*rc) {
        return NULL;
    }
    *isz         = soc_eng_image_bytes(M.fmt, M.layers, SOC_ENG_VOCAB);
    uint8_t * im = malloc(*isz);
    if (!im || soc_eng_build_image(&M, SOC_V3_DESIGN_A16Q4, SOC_ENG_VOCAB, im, *isz) != *isz) {
        *rc = -99;
    }
    soc_eng_model_free(&M);
    return im;
}

int main(void) {
    static model_t B, A, C;
    build(&B);
    copy(&A, &B);
    static const char * const out_m[]  = { "output.weight", NULL };
    static const char * const qkv0[]   = { "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", NULL };
    static const char * const gu1[]    = { "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight", NULL };
    push(&A, "output_norm.weight", 2, out_m); /* up to ~30: k = 2 */
    push(&A, "blk.0.attn_norm.weight", 1, qkv0);
    push(&A, "blk.1.ffn_norm.weight", 3, gu1); /* up to ~60: k = 3 */

    int      rca, rcb;
    uint32_t ra, rb;
    size_t   sa = 0, sb = 0;
    uint8_t *ia = image_of(&A, &rca, &ra, &sa), *ib = image_of(&B, &rcb, &rb, &sb);
    char     what[160];
    snprintf(what, sizeof(what), "in-range model: built (rc %d), no norm vector rescaled (%u)", rcb, rb);
    check(rcb == 0 && rb == 0, what);
    snprintf(what, sizeof(what), "out-of-range model: built (rc %d), 3 norm vectors rescaled (%u)", rca, ra);
    check(rca == 0 && ra == 3, what);
    check(ia && ib && sa == sb && !memcmp(ia, ib, sa), "the two models give byte-identical model images");

    /* 2. subnormal scales: blk.0.attn_q row 0 blocks 0 and 1 get 0x0001 and 0x0300 in A; x 2^1 must be exact. */
    {
        copy(&C, &A);
        uint8_t *      q = find(&C, "blk.0.attn_q.weight")->data;
        const uint16_t h0 = 0x0001, h1 = 0x0300;
        q[0] = (uint8_t) h0, q[1] = (uint8_t) (h0 >> 8), q[18] = (uint8_t) h1, q[19] = (uint8_t) (h1 >> 8);
        soc_eng_model  M;
        uint32_t       r;
        const int      rc = soc_eng_model_from_gguf_ex(C.t, C.n, &M, &r);
        const uint8_t *rec = M.layer[0].wq; /* record: the row's scales first */
        const uint16_t g0 = rc ? 0 : (uint16_t) (rec[0] | rec[1] << 8), g1 = rc ? 0 : (uint16_t) (rec[2] | rec[3] << 8);
        snprintf(what, sizeof(what), "subnormal scales x 2: 0x%04x -> 0x%04x, 0x%04x -> 0x%04x (values %.6g, %.6g)", h0, g0, h1, g1,
                 (double) soc_fp16_to_fp32(g0), (double) soc_fp16_to_fp32(g1));
        check(rc == 0 && soc_fp16_to_fp32(g0) == 2.0f * soc_fp16_to_fp32(h0) && soc_fp16_to_fp32(g1) == 2.0f * soc_fp16_to_fp32(h1), what);
        if (!rc) {
            soc_eng_model_free(&M);
        }
        soc_gguf_free(C.t, C.n);
    }

    /* 3a. a negative norm weight */
    {
        copy(&C, &B);
        ((float *) (void *) find(&C, "blk.1.attn_norm.weight")->data)[7] = -0.5f;
        soc_eng_model M;
        const int     rc = soc_eng_model_from_gguf_ex(C.t, C.n, &M, NULL);
        snprintf(what, sizeof(what), "a negative norm weight is refused (rc %d, want -2)", rc);
        check(rc == -2, what);
        soc_gguf_free(C.t, C.n);
    }
    /* 3b. a rescale that overflows: output.weight has a scale of 2^15 (exponent field 30) and output_norm needs x 4 */
    {
        copy(&C, &A);
        uint8_t * o = find(&C, "output.weight")->data;
        o[0] = 0x00, o[1] = 0x78; /* 0x7800 = 32768 */
        soc_eng_model M;
        const int     rc = soc_eng_model_from_gguf_ex(C.t, C.n, &M, NULL);
        snprintf(what, sizeof(what), "a rescale that would overflow an FP16 scale is refused (rc %d, want -2)", rc);
        check(rc == -2, what);
        soc_gguf_free(C.t, C.n);
    }

    free(ia), free(ib);
    soc_gguf_free(A.t, A.n);
    soc_gguf_free(B.t, B.n);
    printf("%d checks, %d failed\nRESULT: %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
