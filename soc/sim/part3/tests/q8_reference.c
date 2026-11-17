/* Standalone Q8_0 dot product extracted from llama.cpp/GGML.
 * Copied from Lab2/part3/quants_modified.c for self-contained Lab3 tests.
 * n counts elements (a multiple of 32); each block stores a binary16 scale
 * and 32 signed bytes. This scalar implementation supports only nrc=1.
 * The original signature is retained; bs, bx, and by are unused.
 */
#include <assert.h>
#include <float.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#ifdef __cplusplus
#define Q8_STATIC_ASSERT static_assert
#else
#define Q8_STATIC_ASSERT _Static_assert
#endif

#define QK8_0 32

typedef struct {
    uint16_t d;  /* IEEE 754 binary16 bits, not an integer scale */
    int8_t qs[QK8_0];
} block_q8_0;

Q8_STATIC_ASSERT(sizeof(block_q8_0) == 34, "Q8_0 block layout must match GGML");
Q8_STATIC_ASSERT(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
                 FLT_MAX_EXP == 128, "requires IEEE 754 binary32 float");

/* No GGML lookup table or initialization is needed. memcpy avoids aliasing. */
static float q8_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t mantissa = h & 0x03ffu;
    const uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t bits;
    //denormalized numbers, zero, infinity, and NaN are handled correctly
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --e;
            }
            bits = sign | ((uint32_t) (e + 127) << 23) |
                   ((mantissa & 0x03ffu) << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

/* Scalar Q8_0 dot product: integer products within each block, then scaling. */
static void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc) {
    assert(n >= 0 && n % QK8_0 == 0);
    (void) nrc;
    (void) bs;
    (void) bx;
    (void) by;

    const block_q8_0 *x = (const block_q8_0 *) vx;
    const block_q8_0 *y = (const block_q8_0 *) vy;
    const int nb = n / QK8_0;
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        int32_t dot = 0;
        for (int j = 0; j < QK8_0; ++j) {
            dot += (int32_t) x[b].qs[j] * (int32_t) y[b].qs[j];
        }
        sum += dot * (q8_fp16_to_fp32(x[b].d) * q8_fp16_to_fp32(y[b].d));
    }

    *s = sum;
}

#undef Q8_STATIC_ASSERT

#ifdef __cplusplus
extern "C" {
#endif

float accel_reference(int n, const int8_t *x, const int8_t *y,
                       const uint16_t *dx, const uint16_t *dy) {
    block_q8_0 bx[128], by[128];
    assert(n >= 0 && n <= 4096 && n % QK8_0 == 0);
    for (int b = 0; b < n / QK8_0; ++b) {
        bx[b].d = dx[b];
        by[b].d = dy[b];
        memcpy(bx[b].qs, x + b * QK8_0, QK8_0);
        memcpy(by[b].qs, y + b * QK8_0, QK8_0);
    }
    float result;
    ggml_vec_dot_q8_0_q8_0(n, &result, 0, bx, 0, by, 0, 1);
    return result;
}

#ifdef __cplusplus
}
#endif
