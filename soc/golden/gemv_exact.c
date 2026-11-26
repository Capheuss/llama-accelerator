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
 * SOC_ACCEL_MAX_BLOCKS (160) terms stay below 2^107, as Lab 2's ap_fixed<107,59>.
 * A16 activations: units of 2^(-24 + SOC_A16_EXP_MIN) = 2^-56. |dot| <= 32 x 128 x 32768 = 2^27 (2^23 for
 * Q4_0), the weight significand < 2^11, the shift ew + e - SOC_A16_EXP_MIN <= 29 + 40, so one term is at
 * most 2^107 and 160 terms stay below 2^115: a signed 116-bit accumulator (112 bits for Q4_0). */
__extension__ typedef __int128 soc_i128;
__extension__ typedef unsigned __int128 soc_u128;
_Static_assert(SOC_ACCEL_MAX_BLOCKS <= 256, "accumulator bound assumes at most 2^8 blocks");
_Static_assert(SOC_A16_EXP_MAX - SOC_A16_EXP_MIN <= 40, "A16 accumulator bound assumes an exponent range of 40");
#define A16_UNIT_LOG2 (-24 + SOC_A16_EXP_MIN)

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

/* Weight value j of block b. */
static int32_t w_value(uint32_t fmt, uint32_t cols, const uint8_t * w, uint32_t b, uint32_t j) {
    if (fmt == SOC_FMT_Q8_0) {
        return ((const int8_t *) (w + SOC_ACCEL_SCALE_BYTES(cols)))[SOC_ACCEL_BLOCK * b + j];
    }
    return q4_value(w + SOC_ACCEL_SCALE_BYTES(cols) + (SOC_ACCEL_BLOCK / 2) * b, j);
}

/* A16 value j of block b. */
static int32_t a16_value(uint32_t cols, const uint8_t * a, uint32_t b, uint32_t j) {
    const uint8_t * p = a + SOC_A16_EXP_BYTES(cols) + 2u * (SOC_ACCEL_BLOCK * b + j);
    return (int16_t) (uint16_t) (p[0] | (p[1] << 8));
}

/* Integer dot product of block b against a Q8_0 activation record. */
static int32_t block_dot(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a, uint32_t b) {
    const int8_t * av = (const int8_t *) (a + SOC_ACCEL_SCALE_BYTES(cols)) + SOC_ACCEL_BLOCK * b;
    int32_t        dot = 0;
    for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
        dot += w_value(fmt, cols, w, b, j) * (int32_t) av[j];
    }
    return dot;
}

/* The same against an A16 record: |dot| <= 2^27. */
static int32_t block_dot_a16(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a, uint32_t b) {
    int32_t dot = 0;
    for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
        dot += w_value(fmt, cols, w, b, j) * a16_value(cols, a, b, j);
    }
    return dot;
}

static float quiet_nan(void) {
    const uint32_t qnan = 0x7fc00000u;
    float          f;
    memcpy(&f, &qnan, sizeof(f));
    return f;
}

/* Round sum x 2^unit_log2 to FP32, nearest even. |sum| < 2^115 and unit_log2 >= -56, so the result is
 * normal and finite. */
static float round_to_f32(soc_i128 sum, int unit_log2) {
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
    const float r = ldexpf((float) (uint32_t) mag, shift + unit_log2); /* < 2^24 and a power of two: both exact */
    return neg ? -r : r;
}

float soc_gemv_row_exact(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    soc_i128       sum = 0;
    for (uint32_t b = 0; b < nb; b++) {
        int      nw, na;
        uint32_t mw, ma, ew, ea;
        if (!fp16_parts(scale_at(w, b), &nw, &mw, &ew) || !fp16_parts(scale_at(a, b), &na, &ma, &ea)) {
            return quiet_nan();
        }
        soc_i128 t = (soc_i128) block_dot(fmt, cols, w, a, b) * (soc_i128) (mw * ma);
        t <<= ew + ea; /* term in units of 2^-48 */
        sum += nw != na ? -t : t;
    }
    return round_to_f32(sum, -48);
}

/* The exact sum of one row against an A16 record, in units of 2^-56 (engine.h declares it for the
 * whole-model engine, which rounds it to its own fixed format instead of FP32). */
soc_i128 soc_gemv_row_sum_a16(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a, int * nan);
soc_i128 soc_gemv_row_sum_a16(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a, int * nan) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK;
    soc_i128       sum = 0;
    *nan               = 0;
    for (uint32_t b = 0; b < nb; b++) {
        int      nw;
        uint32_t mw, ew;
        const int e = (int8_t) a[b];
        if (!fp16_parts(scale_at(w, b), &nw, &mw, &ew) || e < SOC_A16_EXP_MIN || e > SOC_A16_EXP_MAX) {
            *nan = 1;
            return 0;
        }
        soc_i128 t = (soc_i128) block_dot_a16(fmt, cols, w, a, b) * (soc_i128) mw;
        t <<= ew + (uint32_t) (e - SOC_A16_EXP_MIN); /* term in units of 2^-56 */
        sum += nw ? -t : t;
    }
    return sum;
}

float soc_gemv_row_exact_a16(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    int            nan;
    const soc_i128 sum = soc_gemv_row_sum_a16(fmt, cols, w, a, &nan);
    return nan ? quiet_nan() : round_to_f32(sum, A16_UNIT_LOG2);
}

float soc_gemv_row_exact_act(uint32_t fmt, uint32_t act, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    return act == SOC_ACT_A16 ? soc_gemv_row_exact_a16(fmt, cols, w, a) : soc_gemv_row_exact(fmt, cols, w, a);
}

size_t soc_act_record_bytes(uint32_t act, uint32_t cols) {
    return act == SOC_ACT_Q8_0 ? SOC_ACCEL_RECORD_BYTES(cols) : act == SOC_ACT_A16 ? SOC_A16_RECORD_BYTES(cols) : 0;
}

void soc_a16_from_f32(uint32_t cols, const float * x, uint8_t * record) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK, eb = SOC_A16_EXP_BYTES(cols);
    memset(record, 0, eb);
    for (uint32_t b = 0; b < nb; b++) {
        const float * xb = x + SOC_ACCEL_BLOCK * b;
        float         m  = 0.0f;
        int           finite = 1;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            finite &= isfinite(xb[j]) != 0;
            m = fabsf(xb[j]) > m ? fabsf(xb[j]) : m;
        }
        int e = SOC_A16_EXP_MIN;
        if (!finite) {
            e = SOC_A16_EXP_NAN;
        } else if (m > 0.0f) {
            int k;
            frexpf(m, &k);  /* m < 2^k, so m / 2^(k - 15) < 2^15 */
            e = k - 15;
            if (rintf(ldexpf(m, -e)) > (float) SOC_A16_VAL_MAX) {
                e++;
            }
            e = e < SOC_A16_EXP_MIN ? SOC_A16_EXP_MIN : e > SOC_A16_EXP_MAX ? SOC_A16_EXP_MAX : e;
        }
        record[b] = (uint8_t) (int8_t) e;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            float v = finite ? rintf(ldexpf(xb[j], -e)) : 0.0f; /* power-of-two scaling is exact here */
            v = v > (float) SOC_A16_VAL_MAX ? (float) SOC_A16_VAL_MAX : v < -(float) SOC_A16_VAL_MAX ? -(float) SOC_A16_VAL_MAX : v;
            const uint16_t u = (uint16_t) (int16_t) v;
            record[eb + 2u * (SOC_ACCEL_BLOCK * b + j)]      = (uint8_t) u;
            record[eb + 2u * (SOC_ACCEL_BLOCK * b + j) + 1u] = (uint8_t) (u >> 8);
        }
    }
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

void soc_gemv_exact_job_act(uint32_t fmt, uint32_t act, uint32_t rows, uint32_t cols, uint32_t vecs,
                            const uint8_t * w, const uint8_t * a, float * res) {
    const size_t wb = soc_weight_record_bytes(fmt, cols), ab = soc_act_record_bytes(act, cols);
    for (uint32_t v = 0; v < vecs; v++) {
        for (uint32_t r = 0; r < rows; r++) {
            res[(size_t) v * SOC_GEMV_RES_STRIDE(rows) + r] = soc_gemv_row_exact_act(fmt, act, cols, w + r * wb, a + v * ab);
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

double soc_gemv_row_a16_double(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    double sum = 0.0;
    for (uint32_t b = 0; b < cols / SOC_ACCEL_BLOCK; b++) {
        sum += (double) block_dot_a16(fmt, cols, w, a, b) * (double) soc_fp16_to_fp32(scale_at(w, b)) *
               ldexp(1.0, (int8_t) a[b]);
    }
    return sum;
}

double soc_gemv_row_abs_sum_act(uint32_t fmt, uint32_t act, uint32_t cols, const uint8_t * w, const uint8_t * a) {
    if (act != SOC_ACT_A16) {
        return soc_gemv_row_abs_sum_fmt(fmt, cols, w, a);
    }
    double s = 0.0;
    for (uint32_t b = 0; b < cols / SOC_ACCEL_BLOCK; b++) {
        double e = 0.0;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            e += fabs((double) w_value(fmt, cols, w, b, j) * (double) a16_value(cols, a, b, j));
        }
        s += e * fabs((double) soc_fp16_to_fp32(scale_at(w, b))) * ldexp(1.0, (int8_t) a[b]);
    }
    return s;
}
