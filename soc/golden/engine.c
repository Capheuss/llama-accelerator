/* Whole-model engine golden model (#81 Part B). See engine.h. Build with -ffp-contract=off. */
#include "engine.h"

#include <math.h>
#include <string.h>

__extension__ typedef unsigned __int128 soc_eng_u128;

soc_eng_i128 soc_eng_rshift_even(soc_eng_i128 v, int s) {
    if (s <= 0) {
        return v << -s;
    }
    const int          neg = v < 0;
    soc_eng_u128       m   = neg ? (soc_eng_u128) -v : (soc_eng_u128) v;
    const soc_eng_u128 rem = m & (((soc_eng_u128) 1 << s) - 1), half = (soc_eng_u128) 1 << (s - 1);
    m >>= s;
    if (rem > half || (rem == half && (m & 1))) {
        m++;
    }
    return neg ? -(soc_eng_i128) m : (soc_eng_i128) m;
}

int32_t soc_eng_sat32(soc_eng_i128 v) {
    return v > INT32_MAX ? INT32_MAX : v < INT32_MIN ? INT32_MIN : (int32_t) v;
}

/* x x 2^frac to an integer, round to nearest even: exact for any finite float (power-of-two scaling). */
static soc_eng_i128 f32_scaled(float x, int frac) {
    const double d = ldexp((double) x, frac); /* exact: a float has 24 significant bits */
    return (soc_eng_i128) nearbyint(d);       /* default rounding mode: ties to even */
}

int32_t soc_eng_x32_from_f32(float x) {
    return isfinite(x) ? soc_eng_sat32(f32_scaled(x, SOC_ENG_X32_FRAC)) : 0;
}

double soc_eng_x32_to_double(int32_t v) {
    return ldexp((double) v, -SOC_ENG_X32_FRAC);
}

uint32_t soc_eng_nw_from_f32(float w) {
    const soc_eng_i128 q = f32_scaled(w, SOC_ENG_NW_FRAC);
    return q < 0 ? 0u : q > 0xFFFFFF ? 0xFFFFFFu : (uint32_t) q;
}

int32_t soc_eng_x32_from_sum(soc_eng_i128 sum) {
    return soc_eng_sat32(soc_eng_rshift_even(sum, 56 - SOC_ENG_X32_FRAC));
}

static int msb128(soc_eng_u128 m) {
    int p = -1;
    while (m) {
        m >>= 1;
        p++;
    }
    return p;
}

void soc_a16_from_exact(uint32_t cols, const soc_eng_i128 * v, int unit_log2, uint8_t * record) {
    const uint32_t nb = cols / SOC_ACCEL_BLOCK, eb = SOC_A16_EXP_BYTES(cols);
    memset(record, 0, eb);
    for (uint32_t b = 0; b < nb; b++) {
        const soc_eng_i128 * vb = v + SOC_ACCEL_BLOCK * b;
        soc_eng_u128         mx = 0;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            const soc_eng_u128 a = vb[j] < 0 ? (soc_eng_u128) -vb[j] : (soc_eng_u128) vb[j];
            mx                   = a > mx ? a : mx;
        }
        int e = SOC_A16_EXP_MIN;
        if (mx) {
            /* mx < 2^(p+1): at exponent e the largest value is mx x 2^(unit - e) < 2^(p + 1 + unit - e), so
             * e = p + 1 + unit - 15 keeps it below 2^15; one more if it rounds up to 32768. */
            e = msb128(mx) + 1 + unit_log2 - 15;
            e = e < SOC_A16_EXP_MIN ? SOC_A16_EXP_MIN : e;
            if (e <= SOC_A16_EXP_MAX && soc_eng_rshift_even((soc_eng_i128) mx, e - unit_log2) > SOC_A16_VAL_MAX) {
                e++;
            }
            e = e > SOC_A16_EXP_MAX ? SOC_A16_EXP_MAX : e;
        }
        record[b] = (uint8_t) (int8_t) e;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            soc_eng_i128 q = soc_eng_rshift_even(vb[j], e - unit_log2);
            q              = q > SOC_A16_VAL_MAX ? SOC_A16_VAL_MAX : q < -SOC_A16_VAL_MAX ? -SOC_A16_VAL_MAX : q;
            const uint16_t u = (uint16_t) (int16_t) q;
            record[eb + 2 * (SOC_ACCEL_BLOCK * b + j)]     = (uint8_t) u;
            record[eb + 2 * (SOC_ACCEL_BLOCK * b + j) + 1] = (uint8_t) (u >> 8);
        }
    }
}

double soc_a16_value(uint32_t cols, const uint8_t * record, uint32_t i) {
    const uint8_t * p = record + SOC_A16_EXP_BYTES(cols) + 2 * i;
    const int16_t   v = (int16_t) (uint16_t) (p[0] | (p[1] << 8));
    return ldexp((double) v, (int8_t) record[i / SOC_ACCEL_BLOCK]);
}

/* floor(sqrt(n)) for n < 2^126. */
static soc_eng_u128 isqrt128(soc_eng_u128 n) {
    soc_eng_u128 r = 0, bit = (soc_eng_u128) 1 << 124;
    while (bit > n) {
        bit >>= 2;
    }
    while (bit) {
        if (n >= r + bit) {
            n -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

/* 1/rms x 2^24 = 2^24 / sqrt((ss / n + eps) 2^-38) = sqrt(n 2^86 / T) with T = ss + n eps (units 2^-38):
 * Q = floor(n 2^86 / T), then r = sqrt(Q) rounded to nearest (Q > s^2 + s iff sqrt(Q) > s + 1/2). */
uint64_t soc_eng_rms_inv(uint32_t n, const int32_t * x) {
    soc_eng_u128 ss = 0;
    for (uint32_t i = 0; i < n; i++) {
        ss += (soc_eng_u128) ((int64_t) x[i] * (int64_t) x[i]);
    }
    const soc_eng_u128 T = ss + (soc_eng_u128) n * SOC_ENG_EPS_U38;
    const soc_eng_u128 Q = ((soc_eng_u128) n << (2 * SOC_ENG_INV_FRAC + 2 * SOC_ENG_X32_FRAC)) / T;
    const soc_eng_u128 s = isqrt128(Q);
    return (uint64_t) (s + (Q - s * s > s ? 1 : 0));
}

void soc_eng_rmsnorm_a16(uint32_t n, const int32_t * x, const uint32_t * w, uint8_t * record) {
    const uint64_t r = soc_eng_rms_inv(n, x);
    soc_eng_i128   y[SOC_ENG_FFN];
    for (uint32_t i = 0; i < n; i++) {
        y[i] = (soc_eng_i128) x[i] * (soc_eng_i128) r * (soc_eng_i128) w[i]; /* < 2^31 2^34 2^24 = 2^89 */
    }
    soc_a16_from_exact(n, y, -(SOC_ENG_X32_FRAC + SOC_ENG_INV_FRAC + SOC_ENG_NW_FRAC), record);
}

void soc_eng_rope_table(int32_t table[SOC_ENG_CTX][SOC_ENG_PAIRS][2]) {
    for (uint32_t p = 0; p < SOC_ENG_CTX; p++) {
        for (uint32_t i = 0; i < SOC_ENG_PAIRS; i++) {
            const double theta = (double) p * pow(SOC_ENG_ROPE_BASE, -2.0 * (double) i / (double) SOC_ENG_HEAD);
            table[p][i][0]     = (int32_t) nearbyint(ldexp(cos(theta), SOC_ENG_ROPE_FRAC));
            table[p][i][1]     = (int32_t) nearbyint(ldexp(sin(theta), SOC_ENG_ROPE_FRAC));
        }
    }
}

void soc_eng_rope(int32_t table[SOC_ENG_CTX][SOC_ENG_PAIRS][2], uint32_t pos, int32_t * x) {
    for (uint32_t h = 0; h < SOC_ENG_HEADS; h++) {
        for (uint32_t i = 0; i < SOC_ENG_PAIRS; i++) {
            int32_t *     q = x + SOC_ENG_HEAD * h + 2 * i;
            const int64_t c = table[pos][i][0], s = table[pos][i][1], a = q[0], b = q[1];
            q[0] = soc_eng_sat32(soc_eng_rshift_even((soc_eng_i128) (a * c - b * s), SOC_ENG_ROPE_FRAC));
            q[1] = soc_eng_sat32(soc_eng_rshift_even((soc_eng_i128) (a * s + b * c), SOC_ENG_ROPE_FRAC));
        }
    }
}

/* ---- attention ---- */

void soc_eng_kv_record(const int32_t * x, uint8_t * record) {
    soc_eng_i128 v[SOC_ENG_DIM];
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        v[i] = x[i];
    }
    soc_a16_from_exact(SOC_ENG_DIM, v, -SOC_ENG_X32_FRAC, record);
}

void soc_eng_exp2_table(uint32_t table[1u << SOC_ENG_EXP_BITS]) {
    for (uint32_t f = 0; f < (1u << SOC_ENG_EXP_BITS); f++) {
        table[f] = (uint32_t) nearbyint(ldexp(exp2(-ldexp((double) f, -SOC_ENG_EXP_BITS)), SOC_ENG_P_FRAC));
    }
}

static int32_t a16_int(const uint8_t * rec, uint32_t i) {
    const uint8_t * p = rec + SOC_A16_EXP_BYTES(SOC_ENG_DIM) + 2 * i;
    return (int16_t) (uint16_t) (p[0] | (p[1] << 8));
}

static int a16_exp(const uint8_t * rec, uint32_t i) {
    return (int8_t) rec[i / SOC_ACCEL_BLOCK];
}

/* Scores: s = round(sum_i q_i k_i x 2^-64 x C x 2^-32 x 2^19) with C = round(2^32 / sqrt(48)): the exact
 * dot product (q and k both A16, every term shifted to units of 2^-64; exponents are -32 .. -3 for
 * values from X32, so a term is below 2^88), times C, rounded once to X32.
 * Softmax: m = max s; z = (m - s) log2(e) in units of 2^-12 (rounded); p = round(T[z mod 4096] x 2^-(z div
 * 4096)), T[f] = round(2^24 x 2^(-f / 4096)), so p = 2^24 at the maximum and S = sum p >= 2^24.
 * Output: acc_d = sum_t p_t v_t,d exactly (units 2^-56); R = floor((2^56 + floor(S / 2)) / S), 2^23 .. 2^32;
 * out_d = round(acc_d R 2^-69), nearest even. acc_d < 2^88, so acc_d R < 2^120. */
void soc_eng_attention(const uint32_t * exp2_table, const int32_t * q, const uint8_t * k, const uint8_t * v, uint32_t n,
                       int32_t * out, uint32_t * p, uint64_t * sum) {
    uint8_t qa[SOC_ENG_KV_BYTES];
    soc_eng_kv_record(q, qa);
    int32_t  s[SOC_ENG_CTX];
    uint32_t pr[SOC_ENG_CTX];
    for (uint32_t h = 0; h < SOC_ENG_HEADS; h++) {
        int32_t m = INT32_MIN;
        for (uint32_t t = 0; t < n; t++) {
            const uint8_t * kt  = k + (size_t) t * SOC_ENG_KV_BYTES;
            soc_eng_i128    dot = 0;
            for (uint32_t d = 0; d < SOC_ENG_HEAD; d++) {
                const uint32_t i  = SOC_ENG_HEAD * h + d;
                const int      sh = a16_exp(qa, i) + a16_exp(kt, i) + 64;
                const soc_eng_i128 pq = (soc_eng_i128) ((int64_t) a16_int(qa, i) * a16_int(kt, i));
                dot += sh >= 0 ? pq << sh : soc_eng_rshift_even(pq, -sh);
            }
            s[t] = soc_eng_sat32(soc_eng_rshift_even(dot * (soc_eng_i128) SOC_ENG_QK_SCALE, 64 + 32 - SOC_ENG_X32_FRAC));
            m    = s[t] > m ? s[t] : m;
        }
        uint64_t S = 0;
        for (uint32_t t = 0; t < n; t++) {
            const int64_t  dd = (int64_t) m - s[t];
            const int64_t  z  = (int64_t) soc_eng_rshift_even((soc_eng_i128) dd * SOC_ENG_LOG2E,
                                                             SOC_ENG_X32_FRAC + 30 - SOC_ENG_EXP_BITS);
            const int64_t  sh = z >> SOC_ENG_EXP_BITS;
            const uint32_t tv = exp2_table[z & ((1 << SOC_ENG_EXP_BITS) - 1)];
            pr[t]             = sh > 40 ? 0u : (uint32_t) soc_eng_rshift_even(tv, (int) sh);
            S += pr[t];
            if (p) {
                p[h * n + t] = pr[t];
            }
        }
        if (sum) {
            sum[h] = S;
        }
        const soc_eng_i128 R = (((soc_eng_i128) 1 << 56) + (S >> 1)) / S; /* 2^56 / S, rounded half up */
        for (uint32_t d = 0; d < SOC_ENG_HEAD; d++) {
            const uint32_t i   = SOC_ENG_HEAD * h + d;
            soc_eng_i128   acc = 0;
            for (uint32_t t = 0; t < n; t++) {
                const uint8_t * vt = v + (size_t) t * SOC_ENG_KV_BYTES;
                acc += ((soc_eng_i128) pr[t] * a16_int(vt, i)) << (a16_exp(vt, i) + 32);
            }
            out[i] = soc_eng_sat32(soc_eng_rshift_even(acc * R, 56 + 32 - SOC_ENG_X32_FRAC));
        }
    }
}

/* ---- SwiGLU ---- */

void soc_eng_sigmoid_table(uint32_t table[SOC_ENG_SIG_N + 1]) {
    for (uint32_t i = 0; i <= SOC_ENG_SIG_N; i++) {
        const double x = -(double) SOC_ENG_SIG_RANGE + ldexp((double) i, -SOC_ENG_SIG_STEP);
        table[i]       = (uint32_t) nearbyint(ldexp(1.0 / (1.0 + exp(-x)), SOC_ENG_SIG_FRAC));
    }
}

uint32_t soc_eng_sigmoid_lut(const uint32_t * sig_table, int32_t g) {
    const int     fb = SOC_ENG_X32_FRAC - SOC_ENG_SIG_STEP; /* fraction bits below a table step */
    const int64_t x  = (int64_t) g + ((int64_t) SOC_ENG_SIG_RANGE << SOC_ENG_X32_FRAC);
    if (x < 0) {
        return 0;
    }
    const int64_t i = x >> fb;
    if (i >= (int64_t) SOC_ENG_SIG_N) {
        return sig_table[SOC_ENG_SIG_N];
    }
    const int64_t f = x & ((1 << fb) - 1), lo = sig_table[i], hi = sig_table[i + 1];
    return (uint32_t) (lo + (int64_t) soc_eng_rshift_even((soc_eng_i128) (hi - lo) * f, fb));
}

void soc_eng_swiglu_a16(uint32_t n, const int32_t * gate, const int32_t * up, const uint32_t * sig_table, uint8_t * record) {
    soc_eng_i128 y[SOC_ENG_FFN];
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t sg = soc_eng_sigmoid_lut(sig_table, gate[i]);
        y[i]              = (soc_eng_i128) gate[i] * sg * up[i]; /* < 2^31 2^24 2^31 = 2^86 */
    }
    soc_a16_from_exact(n, y, -(2 * SOC_ENG_X32_FRAC + SOC_ENG_SIG_FRAC), record);
}
