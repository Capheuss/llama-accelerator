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

void soc_eng_rope(const int32_t * table, uint32_t pos, int32_t * x) {
    for (uint32_t h = 0; h < SOC_ENG_HEADS; h++) {
        for (uint32_t i = 0; i < SOC_ENG_PAIRS; i++) {
            int32_t *     q = x + SOC_ENG_HEAD * h + 2 * i;
            const int32_t * cs = table + ((size_t) pos * SOC_ENG_PAIRS + i) * 2;
            const int64_t   c = cs[0], s = cs[1], a = q[0], b = q[1];
            q[0] = soc_eng_sat32(soc_eng_rshift_even((soc_eng_i128) (a * c - b * s), SOC_ENG_ROPE_FRAC));
            q[1] = soc_eng_sat32(soc_eng_rshift_even((soc_eng_i128) (a * s + b * c), SOC_ENG_ROPE_FRAC));
        }
    }
}

/* ---- attention ---- */

int soc_eng_kv_bits = 16;

size_t soc_eng_kv_record_bytes(void) {
    return soc_eng_kv_bits <= 8 ? SOC_ENG_KV8_BYTES : SOC_ENG_KV_BYTES;
}

/* x as A16 (the record layout), its values soc_eng_kv_bits wide: 16 is soc_a16_from_exact; narrower, each
 * 32-value block gets the smallest exponent in -32 .. 8 at which its largest value rounds to at most
 * 2^(bits-1) - 1, and its values are rounded (nearest even) and saturated to +-(2^(bits-1) - 1). */
static void kv_a16(const int32_t * x, uint8_t * record) {
    soc_eng_i128 v[SOC_ENG_DIM];
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        v[i] = x[i];
    }
    if (soc_eng_kv_bits >= 16) {
        soc_a16_from_exact(SOC_ENG_DIM, v, -SOC_ENG_X32_FRAC, record);
        return;
    }
    const int          unit = -SOC_ENG_X32_FRAC, top = soc_eng_kv_bits - 1;
    const soc_eng_i128 vmax = ((soc_eng_i128) 1 << top) - 1;
    const uint32_t     nb = SOC_ENG_DIM / SOC_ACCEL_BLOCK, eb = SOC_A16_EXP_BYTES(SOC_ENG_DIM);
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
            e = msb128(mx) + 1 + unit - top;
            e = e < SOC_A16_EXP_MIN ? SOC_A16_EXP_MIN : e;
            if (e <= SOC_A16_EXP_MAX && soc_eng_rshift_even((soc_eng_i128) mx, e - unit) > vmax) {
                e++;
            }
            e = e > SOC_A16_EXP_MAX ? SOC_A16_EXP_MAX : e;
        }
        record[b] = (uint8_t) (int8_t) e;
        for (uint32_t j = 0; j < SOC_ACCEL_BLOCK; j++) {
            soc_eng_i128 q = soc_eng_rshift_even(vb[j], e - unit);
            q              = q > vmax ? vmax : q < -vmax ? -vmax : q;
            const uint16_t u = (uint16_t) (int16_t) q;
            record[eb + 2 * (SOC_ACCEL_BLOCK * b + j)]     = (uint8_t) u;
            record[eb + 2 * (SOC_ACCEL_BLOCK * b + j) + 1] = (uint8_t) (u >> 8);
        }
    }
}

void soc_eng_kv_record(const int32_t * x, uint8_t * record) {
    if (soc_eng_kv_bits > 8) {
        kv_a16(x, record);
        return;
    }
    /* A8 (#125): the same exponents and values, the values one byte each */
    uint8_t        a[SOC_ENG_KV_BYTES];
    const uint32_t eb = SOC_A16_EXP_BYTES(SOC_ENG_DIM);
    kv_a16(x, a);
    memcpy(record, a, eb);
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        record[eb + i] = a[eb + 2 * i];
    }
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

/* A KV record's value i, A16 or A8 (soc_eng_kv_record_bytes) */
static int32_t kv_int(const uint8_t * rec, uint32_t i) {
    return soc_eng_kv_bits <= 8 ? (int8_t) rec[SOC_A16_EXP_BYTES(SOC_ENG_DIM) + i] : a16_int(rec, i);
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
    uint8_t      qa[SOC_ENG_KV_BYTES];
    const size_t rb = soc_eng_kv_record_bytes();
    kv_a16(q, qa); /* q at the KV records' width, in the A16 layout */
    int32_t  s[SOC_ENG_CTX];
    uint32_t pr[SOC_ENG_CTX];
    for (uint32_t h = 0; h < SOC_ENG_HEADS; h++) {
        int32_t m = INT32_MIN;
        for (uint32_t t = 0; t < n; t++) {
            const uint8_t * kt  = k + (size_t) t * rb;
            soc_eng_i128    dot = 0;
            for (uint32_t d = 0; d < SOC_ENG_HEAD; d++) {
                const uint32_t i  = SOC_ENG_HEAD * h + d;
                const int      sh = a16_exp(qa, i) + a16_exp(kt, i) + 64;
                const soc_eng_i128 pq = (soc_eng_i128) ((int64_t) a16_int(qa, i) * kv_int(kt, i));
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
                const uint8_t * vt = v + (size_t) t * rb;
                acc += ((soc_eng_i128) pr[t] * kv_int(vt, i)) << (a16_exp(vt, i) + 32);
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

/* ---- the whole model ---- */

void soc_eng_tables_init(soc_eng_tables * t) {
    soc_eng_rope_table(t->rope);
    soc_eng_exp2_table(t->exp2);
    soc_eng_sigmoid_table(t->sig);
}

static int32_t q_value(uint32_t fmt, uint32_t cols, const uint8_t * rec, uint32_t j) {
    const uint32_t sb = SOC_ACCEL_SCALE_BYTES(cols);
    if (fmt == SOC_FMT_Q8_0) {
        return (int8_t) rec[sb + j];
    }
    const uint8_t byte = rec[sb + 16 * (j / 32) + (j % 32) % 16];
    return ((j % 32) < 16 ? (byte & 0x0f) : (byte >> 4)) - 8;
}

void soc_eng_embed(uint32_t fmt, const uint8_t * row_record, int32_t * x) {
    for (uint32_t j = 0; j < SOC_ENG_DIM; j++) {
        const uint32_t b = j / SOC_ACCEL_BLOCK;
        const uint16_t h = (uint16_t) (row_record[2 * b] | (row_record[2 * b + 1] << 8));
        const uint32_t ex = (h >> 10) & 0x1f, man = h & 0x3ff;
        const int64_t  m  = ex ? (int64_t) (man | 0x400) : (int64_t) man; /* value m x 2^(e - 24) */
        const int      e  = ex ? (int) ex - 1 : 0;
        const int64_t  v  = (h & 0x8000 ? -m : m) * q_value(fmt, SOC_ENG_DIM, row_record, j);
        x[j]             = soc_eng_sat32(soc_eng_rshift_even((soc_eng_i128) v << e, 24 - SOC_ENG_X32_FRAC));
    }
}

/* rows GEMV results as X32: the core's exact sum, rounded once (an out-of-domain row gives 0). */
static void gemv_x32(uint32_t fmt, uint32_t rows, uint32_t cols, const uint8_t * w, const uint8_t * a, int32_t * out) {
    const size_t wb = soc_weight_record_bytes(fmt, cols);
    for (uint32_t r = 0; r < rows; r++) {
        int                nan;
        const soc_eng_i128 s = soc_gemv_row_sum_a16(fmt, cols, w + r * wb, a, &nan);
        out[r]               = nan ? 0 : soc_eng_x32_from_sum(s);
    }
}

static void add_x32(int32_t * x, const int32_t * d) {
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        x[i] = soc_eng_sat32((soc_eng_i128) x[i] + d[i]);
    }
}

void soc_eng_forward(const soc_eng_model * m, const soc_eng_tables * t, soc_eng_kv * kv, uint32_t token, uint32_t pos,
                     int32_t * logits, int32_t * trace) {
    const size_t erb = soc_weight_record_bytes(m->fmt, SOC_ENG_DIM);
    int32_t      x[SOC_ENG_DIM], q[SOC_ENG_DIM], k[SOC_ENG_DIM], v[SOC_ENG_DIM], o[SOC_ENG_DIM], d[SOC_ENG_DIM];
    int32_t      g[SOC_ENG_FFN], u[SOC_ENG_FFN];
    uint8_t      a[SOC_A16_RECORD_BYTES(SOC_ENG_FFN)];
    soc_eng_embed(m->fmt, m->embd + (size_t) token * erb, x);
    for (uint32_t l = 0; l < m->layers; l++) {
        const soc_eng_layer * L = &m->layer[l];
        soc_eng_rmsnorm_a16(SOC_ENG_DIM, x, L->attn_norm, a);
        gemv_x32(m->fmt, SOC_ENG_DIM, SOC_ENG_DIM, L->wq, a, q);
        gemv_x32(m->fmt, SOC_ENG_DIM, SOC_ENG_DIM, L->wk, a, k);
        gemv_x32(m->fmt, SOC_ENG_DIM, SOC_ENG_DIM, L->wv, a, v);
        soc_eng_rope(&t->rope[0][0][0], pos, q);
        soc_eng_rope(&t->rope[0][0][0], pos, k);
        soc_eng_kv_record(k, kv->k[l] + (size_t) pos * soc_eng_kv_record_bytes());
        soc_eng_kv_record(v, kv->v[l] + (size_t) pos * soc_eng_kv_record_bytes());
        soc_eng_attention(t->exp2, q, kv->k[l], kv->v[l], pos + 1, o, NULL, NULL);
        kv_a16(o, a); /* the o projection's input: A16 of the X32 attention output, at the KV records' width */
        gemv_x32(m->fmt, SOC_ENG_DIM, SOC_ENG_DIM, L->wo, a, d);
        add_x32(x, d);
        soc_eng_rmsnorm_a16(SOC_ENG_DIM, x, L->ffn_norm, a);
        gemv_x32(m->fmt, SOC_ENG_FFN, SOC_ENG_DIM, L->wgate, a, g);
        gemv_x32(m->fmt, SOC_ENG_FFN, SOC_ENG_DIM, L->wup, a, u);
        soc_eng_swiglu_a16(SOC_ENG_FFN, g, u, t->sig, a);
        gemv_x32(m->fmt, SOC_ENG_DIM, SOC_ENG_FFN, L->wdown, a, d);
        add_x32(x, d);
        if (trace) {
            memcpy(trace + (size_t) l * SOC_ENG_DIM, x, sizeof(x));
        }
    }
    soc_eng_rmsnorm_a16(SOC_ENG_DIM, x, m->out_norm, a);
    gemv_x32(m->fmt, SOC_ENG_VOCAB, SOC_ENG_DIM, m->wout, a, logits);
}

/* ---- the model image ---- */

static size_t img_blocks(uint32_t fmt, uint32_t vocab, uint32_t k, size_t * sz) {
    /* sizes of the image's blocks in order: embd, out_norm, wout, then per layer the 9 layer blocks */
    const size_t r288 = soc_weight_record_bytes(fmt, SOC_ENG_DIM), r768 = soc_weight_record_bytes(fmt, SOC_ENG_FFN);
    const size_t norm = 4u * SOC_ENG_DIM;
    switch (k) {
        case SOC_V3_ATTN_NORM:
        case SOC_V3_FFN_NORM:
            return *sz = norm;
        case SOC_V3_WQ:
        case SOC_V3_WK:
        case SOC_V3_WV:
        case SOC_V3_WO:
            return *sz = (size_t) SOC_ENG_DIM * r288;
        case SOC_V3_WGATE:
        case SOC_V3_WUP:
            return *sz = (size_t) SOC_ENG_FFN * r288;
        case SOC_V3_WDOWN:
            return *sz = (size_t) SOC_ENG_DIM * r768;
        default:
            (void) vocab;
            return *sz = 0;
    }
}

size_t soc_eng_image_bytes(uint32_t fmt, uint32_t layers, uint32_t vocab) {
    const size_t r288 = soc_weight_record_bytes(fmt, SOC_ENG_DIM);
    size_t       n    = sizeof(soc_v3_model_header) + 2 * (size_t) vocab * r288 + 4u * SOC_ENG_DIM, sz;
    for (uint32_t l = 0; l < layers; l++) {
        for (uint32_t k = 0; k < SOC_V3_LAYER_BLOCKS; k++) {
            n += img_blocks(fmt, vocab, k, &sz);
        }
    }
    return n;
}

static void put_norm(uint8_t * p, const uint32_t * w) {
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        p[4 * i] = (uint8_t) w[i], p[4 * i + 1] = (uint8_t) (w[i] >> 8), p[4 * i + 2] = (uint8_t) (w[i] >> 16), p[4 * i + 3] = 0;
    }
}

size_t soc_eng_build_image(const soc_eng_model * m, uint32_t design, uint32_t vocab, uint8_t * image, size_t cap) {
    const size_t total = soc_eng_image_bytes(m->fmt, m->layers, vocab);
    const size_t r288  = soc_weight_record_bytes(m->fmt, SOC_ENG_DIM);
    if (total > cap || total > 0xFFFFFFFFu) {
        return 0;
    }
    memset(image, 0, total);
    soc_v3_model_header h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, SOC_V3_MODEL_MAGIC, 8);
    h.version = SOC_V3_MODEL_VERSION, h.design = design, h.fmt = m->fmt, h.layers = m->layers;
    h.dim = SOC_ENG_DIM, h.ffn = SOC_ENG_FFN, h.heads = SOC_ENG_HEADS, h.head = SOC_ENG_HEAD, h.ctx = SOC_ENG_CTX;
    h.vocab = vocab, h.eps_u38 = SOC_ENG_EPS_U38, h.image_bytes = (uint32_t) total;
    size_t off = sizeof(h);
    h.embd     = (uint32_t) off;
    memcpy(image + off, m->embd, (size_t) vocab * r288);
    off += (size_t) vocab * r288;
    h.out_norm = (uint32_t) off;
    put_norm(image + off, m->out_norm);
    off += 4u * SOC_ENG_DIM;
    h.wout = (uint32_t) off;
    memcpy(image + off, m->wout, (size_t) vocab * r288);
    off += (size_t) vocab * r288;
    for (uint32_t l = 0; l < m->layers; l++) {
        const soc_eng_layer * L     = &m->layer[l];
        const uint8_t *       src[] = { NULL, NULL, L->wq, L->wk, L->wv, L->wo, L->wgate, L->wup, L->wdown };
        for (uint32_t k = 0; k < SOC_V3_LAYER_BLOCKS; k++) {
            size_t sz;
            img_blocks(m->fmt, vocab, k, &sz);
            h.layer[l][k] = (uint32_t) off;
            if (k == SOC_V3_ATTN_NORM || k == SOC_V3_FFN_NORM) {
                put_norm(image + off, k == SOC_V3_ATTN_NORM ? L->attn_norm : L->ffn_norm);
            } else {
                memcpy(image + off, src[k], sz);
            }
            off += sz;
        }
    }
    memcpy(image, &h, sizeof(h)); /* little-endian host, as the board */
    return total;
}

static int block_ok(uint32_t off, size_t sz, uint32_t image_bytes) {
    return off % SOC_ACCEL_ALIGN == 0 && off >= sizeof(soc_v3_model_header) && (uint64_t) off + sz <= image_bytes;
}

static void get_norm(const uint8_t * p, uint32_t * w) {
    for (uint32_t i = 0; i < SOC_ENG_DIM; i++) {
        w[i] = (uint32_t) p[4 * i] | ((uint32_t) p[4 * i + 1] << 8) | ((uint32_t) p[4 * i + 2] << 16);
    }
}

uint32_t soc_eng_parse_image(const uint8_t * image, size_t len, uint32_t design, soc_eng_model * m, uint32_t * vocab) {
    soc_v3_model_header h;
    if (len < sizeof(h)) {
        return SOC_ACCEL_ERR_MODEL;
    }
    memcpy(&h, image, sizeof(h));
    const uint32_t fmt = soc_v3_weight_fmt(design);
    int            ok  = !memcmp(h.magic, SOC_V3_MODEL_MAGIC, 8) && h.version == SOC_V3_MODEL_VERSION && h.design == design &&
              h.fmt == fmt && h.layers >= 1 && h.layers <= SOC_V3_MAX_LAYERS && h.dim == SOC_ENG_DIM &&
              h.ffn == SOC_ENG_FFN && h.heads == SOC_ENG_HEADS && h.head == SOC_ENG_HEAD && h.ctx == SOC_ENG_CTX &&
              h.vocab >= 1 && h.vocab <= SOC_V3_VOCAB && h.eps_u38 == SOC_ENG_EPS_U38 && h.image_bytes <= len;
    for (uint32_t i = 0; ok && i < sizeof(h.reserved) / sizeof(h.reserved[0]); i++) {
        ok = h.reserved[i] == 0;
    }
    const size_t r288 = soc_weight_record_bytes(fmt, SOC_ENG_DIM);
    ok = ok && block_ok(h.embd, (size_t) h.vocab * r288, h.image_bytes) && block_ok(h.out_norm, 4u * SOC_ENG_DIM, h.image_bytes) &&
         block_ok(h.wout, (size_t) h.vocab * r288, h.image_bytes);
    for (uint32_t l = 0; ok && l < SOC_V3_MAX_LAYERS; l++) {
        for (uint32_t k = 0; ok && k < SOC_V3_LAYER_BLOCKS; k++) {
            size_t sz;
            img_blocks(fmt, h.vocab, k, &sz);
            ok = l < h.layers ? block_ok(h.layer[l][k], sz, h.image_bytes) : h.layer[l][k] == 0;
        }
    }
    if (!ok) {
        return SOC_ACCEL_ERR_MODEL;
    }
    memset(m, 0, sizeof(*m));
    m->fmt = fmt, m->layers = h.layers, m->embd = image + h.embd, m->wout = image + h.wout;
    get_norm(image + h.out_norm, m->out_norm);
    for (uint32_t l = 0; l < h.layers; l++) {
        soc_eng_layer * L = &m->layer[l];
        get_norm(image + h.layer[l][SOC_V3_ATTN_NORM], L->attn_norm);
        get_norm(image + h.layer[l][SOC_V3_FFN_NORM], L->ffn_norm);
        L->wq = image + h.layer[l][SOC_V3_WQ], L->wk = image + h.layer[l][SOC_V3_WK], L->wv = image + h.layer[l][SOC_V3_WV];
        L->wo = image + h.layer[l][SOC_V3_WO], L->wgate = image + h.layer[l][SOC_V3_WGATE];
        L->wup = image + h.layer[l][SOC_V3_WUP], L->wdown = image + h.layer[l][SOC_V3_WDOWN];
    }
    *vocab = h.vocab;
    return SOC_ACCEL_OK;
}
