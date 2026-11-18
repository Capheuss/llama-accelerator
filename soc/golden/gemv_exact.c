/* Exact fixed-point GEMV golden model (#104). See gemv_exact.h. Build with -ffp-contract=off. */
#include "gemv_exact.h"

#include <float.h>
#include <math.h>
#include <string.h>

#include "gemv_q8_0.h"

_Static_assert(sizeof(soc_q4_0_block) == 18, "Q4_0 block must be 18 bytes");
_Static_assert(sizeof(soc_gemv_vec2_header) == 96, "vector header v2 must be 96 bytes");
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "requires IEEE binary32");

/* 128-bit signed accumulator, in units of 2^-48. Bound: |dot| <= 32 x 128 x 128 = 2^19 (Q8_0; 2^15 for
 * Q4_0), the two significands < 2^22, the shift ew + ea <= 58, so one term is at most 2^99 and
 * SOC_ACCEL_MAX_BLOCKS (160) terms stay below 2^107, as Lab 2's ap_fixed<107,59>. */
__extension__ typedef __int128 soc_i128;
__extension__ typedef unsigned __int128 soc_u128;
_Static_assert(SOC_ACCEL_MAX_BLOCKS <= 256, "accumulator bound assumes at most 2^8 blocks");

/* Finite FP16 = (-1)^s x m x 2^(e - 24), m < 2^11, e in 0 .. 29. Returns 0 for Inf/NaN. */
static int fp16_parts(uint16_t h, int * neg, uint32_t * m, uint32_t * e) {
    const uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    if (exp == 31) {
        return 0;
    }
    *neg = (h >> 15) & 1;
    *m   = exp ? (man | 0x400u) : man;
    *e   = exp ? exp - 1 : 0;
    return 1;
}

static uint16_t scale_at(const uint8_t * rec, uint32_t b) {
    return (uint16_t) (rec[2 * b] | (rec[2 * b + 1] << 8));
}

static int8_t q4_value(const uint8_t * qs, uint32_t j) {
    const uint8_t byte = qs[j % 16];
    return (int8_t) ((j < 16 ? (byte & 0x0f) : (byte >> 4)) - 8);
}

/* Integer dot product of block b. */
static int32_t block_dot(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a, uint32_t b) {
    const int8_t * av = (const int8_t *) (a + SOC_ACCEL_SCALE_BYTES(cols)) + SOC_ACCEL_BLOCK * b;
    int32_t        dot = 0;
    if (fmt == SOC_FMT_Q8_0) {
        const int8_t * wv = (const int8_t *) (w + SOC_ACCEL_SCALE_BYTES(cols)) + SOC_ACCEL_BLOCK * b;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            dot += (int32_t) wv[j] * (int32_t) av[j];
        }
    } else {
        const uint8_t * qs = w + SOC_ACCEL_SCALE_BYTES(cols) + (SOC_ACCEL_BLOCK / 2) * b;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            dot += (int32_t) q4_value(qs, j) * (int32_t) av[j];
        }
    }
    return dot;
}

/* Round sum x 2^-48 to FP32, nearest even. |sum| < 2^107, so the result is normal and finite. */
static float round_to_f32(soc_i128 sum) {
    if (sum == 0) {
        return 0.0f;
    }
    const int neg = sum < 0;
    soc_u128  mag = neg ? (soc_u128) (-sum) : (soc_u128) sum;
    int       msb = 127;
    while (!((mag >> msb) & 1)) {
        msb--;
    }
    int shift = msb > 23 ? msb - 23 : 0;
    if (shift) {
        const soc_u128 rem = mag & (((soc_u128) 1 << shift) - 1), half = (soc_u128) 1 << (shift - 1);
        mag >>= shift;
        if (rem > half || (rem == half && (mag & 1))) {
            mag++;
            if (mag >> 24) { /* carried to 2^24: still exact as a float */
                mag >>= 1;
                shift++;
            }
        }
    }
    const float r = ldexpf((float) (uint32_t) mag, shift - 48); /* < 2^24 and a power of two: both exact */
    return neg ? -r : r;
}

float soc_gemv_row_exact(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    soc_i128       sum = 0;
    for (uint32_t b = 0; b < nb; b++) {
        int      nw, na;
        uint32_t mw, ma, ew, ea;
        if (!fp16_parts(scale_at(w, b), &nw, &mw, &ew) || !fp16_parts(scale_at(a, b), &na, &ma, &ea)) {
            const uint32_t qnan = 0x7fc00000u;
            float          f;
            memcpy(&f, &qnan, sizeof(f));
            return f;
        }
        soc_i128 t = (soc_i128) block_dot(fmt, cols, w, a, b) * (soc_i128) (mw * ma);
        t <<= ew + ea; /* term in units of 2^-48 */
        sum += nw != na ? -t : t;
    }
    return round_to_f32(sum);
}

void soc_gemv_exact_job(uint32_t fmt, uint32_t rows, uint32_t cols, uint32_t vecs, const uint8_t * w,
                        const uint8_t * a, float * res) {
    const size_t wb = soc_weight_record_bytes(fmt, cols), ab = SOC_ACCEL_RECORD_BYTES(cols);
    for (uint32_t v = 0; v < vecs; v++) {
        for (uint32_t r = 0; r < rows; r++) {
            res[(size_t) v * SOC_GEMV_RES_STRIDE(rows) + r] = soc_gemv_row_exact(fmt, cols, w + r * wb, a + v * ab);
        }
    }
}

size_t soc_weight_record_bytes(uint32_t fmt, uint32_t cols) {
    return fmt == SOC_FMT_Q8_0 ? SOC_ACCEL_RECORD_BYTES(cols) : fmt == SOC_FMT_Q4_0 ? SOC_Q4_0_RECORD_BYTES(cols) : 0;
}

void soc_q4_0_pack_row(uint32_t cols, const soc_q4_0_block * blocks, uint8_t * record) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK, sb = SOC_ACCEL_SCALE_BYTES(cols);
    memset(record, 0, sb);
    for (uint32_t b = 0; b < nb; b++) {
        record[2 * b]     = (uint8_t) (blocks[b].d & 0xffu);
        record[2 * b + 1] = (uint8_t) (blocks[b].d >> 8);
        memcpy(record + sb + (SOC_ACCEL_BLOCK / 2) * b, blocks[b].qs, SOC_ACCEL_BLOCK / 2);
    }
}

void soc_q4_0_unpack_row(uint32_t cols, const uint8_t * record, soc_q4_0_block * blocks) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK, sb = SOC_ACCEL_SCALE_BYTES(cols);
    for (uint32_t b = 0; b < nb; b++) {
        blocks[b].d = scale_at(record, b);
        memcpy(blocks[b].qs, record + sb + (SOC_ACCEL_BLOCK / 2) * b, SOC_ACCEL_BLOCK / 2);
    }
}

double soc_gemv_row_abs_sum_fmt(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    if (fmt == SOC_FMT_Q8_0) {
        return soc_gemv_row_abs_sum(cols, w, a);
    }
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    const int8_t * av = (const int8_t *) (a + SOC_ACCEL_SCALE_BYTES(cols));
    double         s  = 0.0;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t * qs = w + SOC_ACCEL_SCALE_BYTES(cols) + (SOC_ACCEL_BLOCK / 2) * b;
        double          e  = 0.0;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            e += fabs((double) q4_value(qs, j) * (double) av[SOC_ACCEL_BLOCK * b + j]);
        }
        s += e * fabs((double) soc_fp16_to_fp32(scale_at(w, b)) * (double) soc_fp16_to_fp32(scale_at(a, b)));
    }
    return s;
}

float soc_gemv_row_q4_0_cpu_generic(uint32_t cols, const uint8_t * w, const uint8_t * a) {
    const uint32_t nb  = cols / SOC_ACCEL_BLOCK;
    float          sum = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const float s = soc_fp16_to_fp32(scale_at(w, b)) * soc_fp16_to_fp32(scale_at(a, b));
        sum += (float) block_dot(SOC_FMT_Q4_0, cols, w, a, b) * s;
    }
    return sum;
}
