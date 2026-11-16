/* Build with -ffp-contract=off: every multiply and add below must round on its own. */
#include "gemv_q8_0.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(soc_q8_0_block) == 34, "Q8_0 block must be 34 bytes");
_Static_assert(sizeof(soc_gemv_vec_header) == 88, "vector header must be 88 bytes");
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "requires IEEE binary32");

float soc_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t man  = h & 0x03ffu;
    if (exp == 0) {
        /* subnormal or zero: exact as integer times 2^-24, never through a half-to-float unit.
         * FP16 -0 decodes to +0 here (INTERFACE.md section 8), where ggml gives -0. No result can show
         * it: every order starts its sum at +0, and +0 + -0 and fma(x, -0, +0) are both +0. */
        const float v = (float) man * 0x1.0p-24f;
        return (h & 0x8000u) && man ? -v : v;
    }
    uint32_t bits;
    if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t scale_at(const uint8_t * rec, uint32_t b) {
    return (uint16_t) (rec[2 * b] | (rec[2 * b + 1] << 8));
}

static const int8_t * values_of(const uint8_t * rec, uint32_t cols) {
    return (const int8_t *) (rec + SOC_ACCEL_SCALE_BYTES(cols));
}

static int32_t block_dot(const int8_t * w, const int8_t * a) {
    int32_t dot = 0;
    for (int j = 0; j < (int) SOC_ACCEL_BLOCK; j++) {
        dot += (int32_t) w[j] * (int32_t) a[j];
    }
    return dot;
}

static float block_scale(const uint8_t * w, const uint8_t * a, uint32_t b) {
    return soc_fp16_to_fp32(scale_at(w, b)) * soc_fp16_to_fp32(scale_at(a, b));
}

void soc_gemv_pack_row(uint32_t cols, const soc_q8_0_block * blocks, uint8_t * record) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    const uint32_t sb = SOC_ACCEL_SCALE_BYTES(cols);
    memset(record, 0, sb);
    for (uint32_t b = 0; b < nb; b++) {
        record[2 * b]     = (uint8_t) (blocks[b].d & 0xffu);
        record[2 * b + 1] = (uint8_t) (blocks[b].d >> 8);
        memcpy(record + sb + SOC_ACCEL_BLOCK * b, blocks[b].qs, SOC_ACCEL_BLOCK);
    }
}

void soc_gemv_unpack_row(uint32_t cols, const uint8_t * record, soc_q8_0_block * blocks) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    const int8_t * v = values_of(record, cols);
    for (uint32_t b = 0; b < nb; b++) {
        blocks[b].d = scale_at(record, b);
        memcpy(blocks[b].qs, v + SOC_ACCEL_BLOCK * b, SOC_ACCEL_BLOCK);
    }
}

float soc_gemv_row_hw(uint32_t cols, const uint8_t * w, const uint8_t * a) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    const int8_t * wv = values_of(w, cols);
    const int8_t * av = values_of(a, cols);
    float acc[SOC_ACCEL_NACC];
    for (uint32_t k = 0; k < SOC_ACCEL_NACC; k++) {
        acc[k] = 0.0f;
    }
    for (uint32_t b = 0; b < nb; b++) {
        const float t = (float) block_dot(wv + SOC_ACCEL_BLOCK * b, av + SOC_ACCEL_BLOCK * b) * block_scale(w, a, b);
        acc[b % SOC_ACCEL_NACC] += t;
    }
    /* pairwise tree: adjacent pairs, level by level */
    for (uint32_t n = SOC_ACCEL_NACC; n > 1; n /= 2) {
        for (uint32_t i = 0; i < n / 2; i++) {
            acc[i] = acc[2 * i] + acc[2 * i + 1];
        }
    }
    return acc[0];
}

static float mul_add(float x, float y, float acc, int fused) {
    return fused ? fmaf(x, y, acc) : acc + x * y;
}

float soc_gemv_row_cpu_generic(uint32_t cols, const uint8_t * w, const uint8_t * a, int fused) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    const int8_t * wv = values_of(w, cols);
    const int8_t * av = values_of(a, cols);
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const int32_t dot = block_dot(wv + SOC_ACCEL_BLOCK * b, av + SOC_ACCEL_BLOCK * b);
        sum = mul_add((float) dot, block_scale(w, a, b), sum, fused);
    }
    return sum;
}

/* Lane l of ggml_vdotq_s32 without __ARM_FEATURE_DOTPROD (vmull_s8 + vpaddlq_s16) over one 16-byte half. */
static int32_t neon_lane_half(const int8_t * w, const int8_t * a, int l) {
    const int idx[4] = { 2 * l, 2 * l + 1, 8 + 2 * l, 9 + 2 * l };
    int32_t s = 0;
    for (int k = 0; k < 4; k++) {
        s += (int32_t) w[idx[k]] * (int32_t) a[idx[k]];
    }
    return s;
}

static void neon_block(float lanes[4], const int8_t * w, const int8_t * a, float scale, int fused) {
    for (int l = 0; l < 4; l++) {
        const float v = (float) (neon_lane_half(w, a, l) + neon_lane_half(w + 16, a + 16, l));
        lanes[l] = mul_add(v, scale, lanes[l], fused);
    }
}

static float neon_addv(const float lanes[4]) {
    return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
}

float soc_gemv_row_cpu_neon(uint32_t cols, const uint8_t * w, const uint8_t * a, int fused) {
    const int fused_lanes = fused & SOC_GEMV_FUSED_LANES;
    const int fused_tail  = fused & SOC_GEMV_FUSED_TAIL;
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    const int8_t * wv = values_of(w, cols);
    const int8_t * av = values_of(a, cols);
    float sumv0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sumv1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t b = 0;
    for (; b + 1 < nb; b += 2) {
        neon_block(sumv0, wv + SOC_ACCEL_BLOCK * b, av + SOC_ACCEL_BLOCK * b, block_scale(w, a, b), fused_lanes);
        neon_block(sumv1, wv + SOC_ACCEL_BLOCK * (b + 1), av + SOC_ACCEL_BLOCK * (b + 1), block_scale(w, a, b + 1), fused_lanes);
    }
    float sum = neon_addv(sumv0) + neon_addv(sumv1);
    for (; b < nb; b++) {
        const int32_t dot = block_dot(wv + SOC_ACCEL_BLOCK * b, av + SOC_ACCEL_BLOCK * b);
        sum = mul_add((float) dot, block_scale(w, a, b), sum, fused_tail);
    }
    return sum;
}

void soc_gemv_hw_job(uint32_t rows, uint32_t cols, uint32_t vecs, const uint8_t * w, const uint8_t * a, float * res) {
    const size_t rb = SOC_ACCEL_RECORD_BYTES(cols);
    const size_t stride = SOC_GEMV_RES_STRIDE(rows);
    /* Each result depends only on its row and its vector (INTERFACE.md section 8), so the loop order is free. */
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t v = 0; v < vecs; v++) {
            res[stride * v + r] = soc_gemv_row_hw(cols, w + rb * r, a + rb * v);
        }
    }
}

void soc_gemv_hw(uint32_t rows, uint32_t cols, const uint8_t * w, const uint8_t * a, float * res) {
    soc_gemv_hw_job(rows, cols, 1, w, a, res);
}

/* Sum of |w_j * a_j| * |scale_b| over all elements. Bounds every partial sum of every grouping. */
double soc_gemv_row_abs_sum(uint32_t cols, const uint8_t * w, const uint8_t * a) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    const int8_t * wv = values_of(w, cols);
    const int8_t * av = values_of(a, cols);
    double s = 0.0;
    for (uint32_t b = 0; b < nb; b++) {
        int64_t m = 0;
        for (int j = 0; j < (int) SOC_ACCEL_BLOCK; j++) {
            m += llabs((long long) wv[SOC_ACCEL_BLOCK * b + j] * av[SOC_ACCEL_BLOCK * b + j]);
        }
        s += (double) m * fabs((double) block_scale(w, a, b));
    }
    return s;
}

double soc_gemv_tol(uint32_t cols, double abs_sum) {
    return 2.0 * (double) (cols / SOC_ACCEL_BLOCK + SOC_GEMV_TOL_EXTRA) * 0x1.0p-24 * abs_sum;
}

int soc_gemv_close(float x, float y, uint32_t cols, double abs_sum) {
    if (isnan(x) || isnan(y)) {
        return 0;
    }
    if (x == y) {
        return 1;
    }
    return fabs((double) x - (double) y) <= soc_gemv_tol(cols, abs_sum);
}
