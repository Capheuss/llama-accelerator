/* The whole-model engine (#81 Part B): the token job of INTERFACE.md 11.5, bit exact with soc_eng_forward
 * (soc/golden/engine.c). Shared by every v3 design: the GEMVs and the embedding decode go through the
 * design's hooks (engine_core.h); everything else is here. Fixed point throughout; formats and their
 * reasoning: README.md.
 *
 * #125 (v4), the same results in less time: the GEMVs' weights come from a reader that runs ahead of them
 * (weight_reader, its own AXI master, a FIFO of SOC_GEMV_WQ_DEPTH beats), so the DDR is busy during the
 * element loops and no GEMV waits for its first beat; the q, k, v copies, the residual adds, RMSNorm's sum
 * of squares, SwiGLU and V's block maxima happen as the GEMV results come out (engine_sink); every other
 * conversion's block maxima are taken in the loop that makes the values, and its values are rounded eight
 * (or KV_LANES) a cycle. K, V and q are computed in the order k, v, q, so one vector (t32) holds them. */
#include "engine_core.h"

#include "engine_tables.h" /* generated: gen_tables.c */

#define DIM    SOC_V3_DIM
#define FFN    SOC_V3_FFN
#define HEADS  SOC_V3_HEADS
#define HEAD   SOC_V3_HEAD
#define CTX    SOC_V3_CTX
#define PAIRS  (HEAD / 2)
#define BEAT   16u
#if SOC_GEMV_KV8
#    define KVB      SOC_V3_KV8_RECORD_BYTES /* 304 */
#    define KV_LANES 16u                     /* values in a KV record beat */
#    define KV_TOP   7                       /* the values' magnitude bits: +-127 */
#else
#    define KVB      SOC_V3_KV_RECORD_BYTES /* 592 */
#    define KV_LANES 8u
#    define KV_TOP   15
#endif
#define X_FRAC 19
#define QK_SCALE 619925131ull /* round(2^32 / sqrt(48)) */
#define LOG2E    1549082005ull /* round(log2(e) 2^30) */
#define EXP_BITS 12
#define SIG_STEP 8
#define SIG_N    (2u * 16u << SIG_STEP)

typedef ap_int<32> x32_t;

/* round(v x 2^-s), nearest even, as soc_eng_rshift_even (floor, then up past half or at half when odd);
 * s < 0 shifts left, exactly. */
template <int W> static ap_int<W> rsh_even(ap_int<W> v, int s) {
#pragma HLS INLINE
    if (s <= 0) {
        return v << -s;
    }
    const ap_int<W>  q    = v >> s;
    const ap_uint<W> mask = (ap_uint<W>(1) << s) - 1;
    const ap_uint<W> rem  = ap_uint<W>(v) & mask, half = ap_uint<W>(1) << (s - 1);
    return q + ((rem > half || (rem == half && q[0])) ? 1 : 0);
}

template <int W> static x32_t sat32(ap_int<W> v) {
#pragma HLS INLINE
    return v > ap_int<W>(INT32_MAX) ? x32_t(INT32_MAX) : v < ap_int<W>(INT32_MIN) ? x32_t(INT32_MIN) : x32_t(v);
}

static uint32_t rd32(const soc_beat_t * mem, uint32_t addr) {
    const soc_beat_t b = mem[addr / BEAT];
    const unsigned   k = (addr % BEAT) / 4;
    return b(32 * k + 31, 32 * k).to_uint();
}

/* ---- A16 / A8 from exact values (soc_a16_from_exact, soc_eng_kv_record) ---- */
/* A block's exponent from its largest magnitude mx (values x 2^unit): the smallest in -32 .. 8 at which
 * every value rounds into +-(2^TOP - 1), saturating only at 8. TOP 15: A16; 7: A8. */
template <int W, int TOP> static ap_int<8> blk_exp(ap_uint<W> mx, int unit) {
#pragma HLS INLINE
    int e = SOC_A16_EXP_MIN;
    if (mx != 0) {
        int p = 0;
        for (int i = 0; i < W; i++) {
            if (mx[i]) {
                p = i;
            }
        }
        e = p + 1 + unit - TOP;
        e = e < SOC_A16_EXP_MIN ? SOC_A16_EXP_MIN : e;
        if (e <= SOC_A16_EXP_MAX && rsh_even<W + 1>(ap_int<W + 1>(mx), e - unit) > ((1 << TOP) - 1)) {
            e++;
        }
        e = e > SOC_A16_EXP_MAX ? SOC_A16_EXP_MAX : e;
    }
    return e;
}

/* One value at its block's exponent, rounded (nearest even) and saturated to +-(2^TOP - 1). */
template <int W, int TOP> static ap_int<16> blk_val(ap_int<W> v, ap_int<8> e, int unit) {
#pragma HLS INLINE
    ap_int<W> q = rsh_even<W>(v, int(e) - unit);
    q           = q > ((1 << TOP) - 1) ? ap_int<W>((1 << TOP) - 1) : q < -((1 << TOP) - 1) ? ap_int<W>(-((1 << TOP) - 1)) : q;
    return ap_int<16>(q);
}

template <int W> static ap_uint<W> mag(ap_int<W> v) {
#pragma HLS INLINE
    return v < 0 ? ap_uint<W>(-v) : ap_uint<W>(v);
}

/* The values pass of a conversion whose block exponents are known: L values a cycle (v and vals cyclic
 * partitioned by L). */
template <int W, int TOP, int L, typename T>
static void blk_vals(uint32_t n, const T * v, int unit, const ap_int<8> exps[SOC_V3_MAX_BLOCKS], ap_int<16> vals[SOC_V3_MAX_COLS]) {
BLK_VALS:
    for (uint32_t q = 0; q < n / L; q++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 18 max = 96
        for (int k = 0; k < L; k++) {
            const uint32_t i = L * q + k;
            vals[i]          = blk_val<W, TOP>(ap_int<W>(v[i]), exps[i / 32], unit);
        }
    }
}

/* ---- the engine's vectors (file scope: engine_sink writes them from inside the core's GEMV) ---- */
static x32_t       g_x[DIM];   /* the residual */
static x32_t       g_t32[DIM]; /* k, then v, then q */
static x32_t       g_o[DIM];   /* the attention output */
static x32_t       g_g[FFN];   /* the gate */
static ap_int<92>  g_y92[DIM]; /* RMSNorm's exact outputs */
static ap_int<90>  g_y90[FFN]; /* SwiGLU's exact outputs */
/* #125: the sink (inside the GEMV core's dataflow) writes g_ss, g_vexp and g_swexp for compute to read after
 * the GEMV. They are small memories (BIND_STORAGE in soc_engine_job), as g_t32 is, rather than registers, and
 * compute copies the exponents into its own partitioned arrays. g_ss is element 0 of an 8-entry array so it
 * is not partitioned into a register.  */
static ap_uint<72> g_ss[8];    /* [0]: sum of squares of g_x */
static ap_int<8>   g_vexp[SOC_V3_MAX_BLOCKS], g_swexp[SOC_V3_MAX_BLOCKS];

uint32_t engine_t32_at(uint32_t r) {
    return ap_uint<32>(g_t32[r]).to_uint();
}

/* ---- RMSNorm (soc_eng_rms_inv, soc_eng_rmsnorm_a16) ---- */
/* floor(num / den) for num < 2^96, den < 2^72, bit by bit. */
static ap_uint<96> div96(ap_uint<96> num, ap_uint<72> den) {
    ap_uint<97> rem = 0;
    ap_uint<96> q   = 0;
DIV96:
    for (int i = 95; i >= 0; i--) {
        rem = (rem << 1) | ap_uint<97>(num[i]);
        if (rem >= den) {
            rem -= den;
            q[i] = 1;
        }
    }
    return q;
}

/* floor(sqrt(n)) for n < 2^96: the digit-by-digit method of isqrt128. */
static ap_uint<48> isqrt96(ap_uint<96> n) {
    ap_uint<98> r = 0, bit = ap_uint<98>(1) << 94, m = n;
SQRT96:
    for (int i = 0; i < 48; i++) {
        if (m >= r + bit) {
            m -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return ap_uint<48>(r);
}

static void load_norm(const soc_beat_t * mem, uint32_t addr, ap_uint<24> w[DIM]) {
LOAD_NORM:
    for (uint32_t q = 0; q < DIM / 4; q++) {
#pragma HLS PIPELINE II = 1
        const soc_beat_t b = mem[addr / BEAT + q];
        for (int k = 0; k < 4; k++) {
            w[4 * q + k] = b(32 * k + 23, 32 * k);
        }
    }
}

/* RMSNorm of g_x, whose sum of squares is g_ss (from the residual add), into A16: y_i = x_i r w_i exactly,
 * its block maxima as it is made, then its values eight a cycle. */
static void rmsnorm(const ap_uint<24> w[DIM], uint32_t eps_u38, ap_int<8> exps[SOC_V3_MAX_BLOCKS], ap_int<16> vals[SOC_V3_MAX_COLS]) {
    const int         unit = -(X_FRAC + 24 + 21);
    const ap_uint<72> T    = g_ss[0] + ap_uint<72>(DIM) * eps_u38;
    const ap_uint<96> Q    = div96(ap_uint<96>(DIM) << 86, T);
    const ap_uint<48> s    = isqrt96(Q);
    const ap_uint<36> r    = ap_uint<36>(s) + ((Q - ap_uint<96>(s) * s > s) ? 1 : 0);
    ap_uint<92>       mx   = 0;
NORM_Y:
    for (uint32_t i = 0; i < DIM; i++) {
#pragma HLS PIPELINE II = 1
        const ap_int<92>  y  = ap_int<92>(g_x[i]) * ap_int<92>(r) * ap_int<92>(w[i]);
        const ap_uint<92> m  = i % 32 == 0 ? ap_uint<92>(0) : mx;
        const ap_uint<92> a  = mag<92>(y);
        const ap_uint<92> nm = a > m ? a : m;
        g_y92[i]             = y;
        mx                   = nm;
        if (i % 32 == 31) {
            exps[i / 32] = blk_exp<92, 15>(nm, unit);
        }
    }
    blk_vals<92, 15, 8, ap_int<92> >(DIM, g_y92, unit, exps, vals);
}

/* The sum of squares of g_x after the embedding (later layers get it from the residual add). */
static void sumsq_x(void) {
    ap_uint<72> ss = 0;
SUMSQ:
    for (uint32_t i = 0; i < DIM; i++) {
#pragma HLS PIPELINE II = 1
        ss += ap_uint<72>(ap_int<64>(g_x[i]) * ap_int<64>(g_x[i]));
    }
    g_ss[0] = ss;
}

/* ---- RoPE (soc_eng_rope) on g_t32, in place, with the block exponents of the A16 / A8 conversion that
 * follows (K's record, q in attention): one instance, one copy of the table ---- */
static void rope(uint32_t pos, ap_int<8> exps[SOC_V3_MAX_BLOCKS]) {
    uint32_t    i  = 0; /* the pair within its head */
    ap_uint<33> mx = 0;
ROPE:
    for (uint32_t j = 0; j < DIM / 2; j++) {
#pragma HLS PIPELINE II = 1
        const ap_int<64> c = ENG_ROPE[(pos * PAIRS + i) * 2], s = ENG_ROPE[(pos * PAIRS + i) * 2 + 1];
        const ap_int<64> a = g_t32[2 * j], b = g_t32[2 * j + 1];
        const x32_t      na = sat32<64>(rsh_even<64>(a * c - b * s, 16));
        const x32_t      nb = sat32<64>(rsh_even<64>(a * s + b * c, 16));
        g_t32[2 * j]        = na;
        g_t32[2 * j + 1]    = nb;
        const ap_uint<33> m = j % 16 == 0 ? ap_uint<33>(0) : mx;
        const ap_uint<33> aa = mag<33>(na), ab = mag<33>(nb);
        const ap_uint<33> nm = aa > m ? (aa > ab ? aa : ab) : (m > ab ? m : ab);
        mx                   = nm;
        if (j % 16 == 15) {
            exps[j / 16] = blk_exp<33, KV_TOP>(nm, -X_FRAC);
        }
        i = i + 1 == PAIRS ? 0u : i + 1;
    }
}

/* ---- KV records (soc_eng_kv_record) from g_t32 and its block exponents ---- */
/* A record is REC_BEATS beats: the exponent beat, then the values, KV_LANES a beat (int16 for A16, int8
 * for A8), rounded as they are written. One pipelined loop, one beat a cycle: one AXI burst. Attention
 * reads a layer's records the same way. */
#define REC_BEATS (1u + DIM / KV_LANES) /* 37, or 19 for A8 */

static void write_record(soc_beat_t * mem, uint32_t addr, const ap_int<8> exps[SOC_V3_MAX_BLOCKS]) {
    const uint32_t base = addr / BEAT;
WRITE_REC:
    for (uint32_t q = 0; q < REC_BEATS; q++) {
#pragma HLS PIPELINE II = 1
        soc_beat_t beat = 0;
        if (q == 0) {
            for (int b = 0; b < (int) (DIM / 32); b++) {
                beat(8 * b + 7, 8 * b) = ap_uint<8>(exps[b]);
            }
        } else {
            for (int k = 0; k < (int) KV_LANES; k++) {
                const uint32_t   i = KV_LANES * (q - 1) + k;
                const ap_int<16> v = blk_val<33, KV_TOP>(ap_int<33>(g_t32[i]), exps[i / 32], -X_FRAC);
#if SOC_GEMV_KV8
                beat(8 * k + 7, 8 * k) = ap_uint<8>(ap_int<8>(v));
#else
                beat(16 * k + 15, 16 * k) = ap_uint<16>(v);
#endif
            }
        }
        mem[base + q] = beat;
    }
}

static ap_int<16> kv_val(const soc_beat_t & beat, int k) {
#pragma HLS INLINE
#if SOC_GEMV_KV8
    return ap_int<8>(beat(8 * k + 7, 8 * k));
#else
    return ap_int<16>(beat(16 * k + 15, 16 * k));
#endif
}

/* ---- attention (soc_eng_attention) ---- */
/* q: g_t32 after RoPE, qe its block exponents (KV_TOP bits). The K (or V) records of positions 0 .. n-1 of
 * one layer are contiguous, so each phase is one pipelined loop over every beat of the region, one beat
 * per cycle: one long burst. A beat holds KV_LANES values of one head and one block (48 and 32 are
 * multiples of 16). out: g_o, and oe its block exponents for the o projection's input. */
static void attention(const soc_beat_t * mem, uint32_t kbase, uint32_t vbase, uint32_t n, const ap_int<8> qe[SOC_V3_MAX_BLOCKS],
                      ap_int<8> oe[SOC_V3_MAX_BLOCKS]) {
    ap_int<8>  ke[DIM / 32];
    ap_int<16> qv[DIM];
#pragma HLS ARRAY_PARTITION variable = ke complete
#pragma HLS ARRAY_PARTITION variable = qv cyclic factor = KV_LANES
    /* q to A16/A8 at 8 a cycle (36 cycles a layer): 16 a cycle for KV8 cost about 4.4k LUTs */
    blk_vals<33, KV_TOP, 8, x32_t>(DIM, g_t32, -X_FRAC, qe, qv);
    static x32_t       sc[HEADS][CTX];
    static ap_uint<25> pr[HEADS][CTX];
    x32_t              m[HEADS];
#pragma HLS ARRAY_PARTITION variable = m complete
    for (uint32_t h = 0; h < HEADS; h++) {
        m[h] = x32_t(INT32_MIN);
    }
    /* Scores: per beat the KV_LANES products q_i k_i of one head, summed (exact) and shifted once by the
     * block's two exponents, into the head's exact dot product; after the head's last beat, scaled and
     * rounded once to X32 (as soc_eng_attention: the sum is the same, grouped by KV_LANES). Shifts: 0 .. 58
     * for A16 values from X32 (exponents <= -2), 0 .. 74 for A8 (<= 5); |dot| < 48 x 2^14 x 2^74 < 2^94. */
    const uint32_t kb0 = kbase / BEAT, vb0 = vbase / BEAT, total = n * REC_BEATS;
    ap_int<96>     dot = 0;
    uint32_t       qb = 0, t = 0;
SCORES:
    for (uint32_t j = 0; j < total; j++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 19 max = 18944
        const soc_beat_t beat = mem[kb0 + j];
        if (qb == 0) {
            for (int b = 0; b < (int) (DIM / 32); b++) {
                ke[b] = beat(8 * b + 7, 8 * b);
            }
        } else {
            const uint32_t i0 = KV_LANES * (qb - 1), h = i0 / HEAD, d0 = i0 % HEAD, b = i0 / 32;
            ap_int<40>     sl = 0; /* KV_LANES products: |sl| < 2^34 */
            for (int k = 0; k < (int) KV_LANES; k++) {
                sl += ap_int<32>(qv[i0 + k]) * ap_int<32>(kv_val(beat, k));
            }
            const int        sh = int(qe[b]) + int(ke[b]) + 64;
            const ap_int<96> dn = (d0 == 0 ? ap_int<96>(0) : dot) + (ap_int<96>(sl) << sh);
            dot                 = dn;
            if (d0 == HEAD - KV_LANES) {
                const x32_t sv = sat32<128>(rsh_even<128>(ap_int<128>(dn) * ap_int<128>(QK_SCALE), 64 + 32 - X_FRAC));
                sc[h][t]       = sv;
                m[h]           = sv > m[h] ? sv : m[h];
            }
        }
        if (qb + 1 == REC_BEATS) {
            qb = 0;
            t++;
        } else {
            qb++;
        }
    }
    ap_uint<64> S[HEADS], R[HEADS];
SOFTMAX:
    for (uint32_t h = 0; h < HEADS; h++) {
        ap_uint<64> sum = 0;
    PROBS:
        for (uint32_t u = 0; u < n; u++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 512
            const ap_int<64>  dd  = ap_int<64>(m[h]) - sc[h][u];
            const ap_int<96>  z   = rsh_even<96>(ap_int<96>(dd) * ap_int<96>(LOG2E), X_FRAC + 30 - EXP_BITS);
            const ap_int<96>  shf = z >> EXP_BITS;
            const uint32_t    tv  = ENG_EXP2[(uint32_t) (z & ((1 << EXP_BITS) - 1))];
            const ap_uint<25> p   = shf > 40 ? ap_uint<25>(0) : ap_uint<25>(rsh_even<40>(ap_int<40>(tv), (int) shf));
            pr[h][u]              = p;
            sum += p;
        }
        S[h] = sum;
        /* R = floor((2^56 + floor(S / 2)) / S) */
        ap_uint<64> num = (ap_uint<64>(1) << 56) + (S[h] >> 1), rem = 0, quo = 0;
        for (int i = 63; i >= 0; i--) {
            rem = (rem << 1) | ap_uint<64>(num[i]);
            if (rem >= S[h]) {
                rem -= S[h];
                quo[i] = 1;
            }
        }
        R[h] = quo;
    }
    /* Weighted sum: per beat KV_LANES of the 288 accumulators, p_t v_i shifted by the block's exponent + 32;
     * an accumulator is touched once per record, so there is no dependence between beats. 80 bits, not
     * the golden model's 128: |p_t v_i 2^sh| <= p_t 2^45 for A16 (exponents <= -2), p_t 2^44 for A8 (values
     * <= 127, exponents <= 5), so |acc| <= S 2^45 <= 2^78 (S <= 512 x 2^24). Narrower than 100 bits so the
     * add into the LUTRAM accumulator closes 250 MHz. */
    ap_int<80> acc[DIM];
#pragma HLS ARRAY_PARTITION variable = acc cyclic factor = KV_LANES
#pragma HLS DEPENDENCE variable = acc type = inter false
    for (uint32_t i = 0; i < DIM; i++) {
#pragma HLS UNROLL factor = KV_LANES
#pragma HLS PIPELINE II = 1
        acc[i] = 0;
    }
    qb = 0, t = 0;
WEIGHTED:
    for (uint32_t j = 0; j < total; j++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 19 max = 18944
        const soc_beat_t beat = mem[vb0 + j];
        if (qb == 0) {
            for (int b = 0; b < (int) (DIM / 32); b++) {
                ke[b] = beat(8 * b + 7, 8 * b);
            }
        } else {
            const uint32_t    i0 = KV_LANES * (qb - 1), h = i0 / HEAD, b = i0 / 32;
            const ap_uint<25> p  = pr[h][t];
            const int         sh = int(ke[b]) + 32;
#if SOC_GEMV_KV8
            /* A8: the beat's 16 lanes share the block's shift, so p is shifted once (p 2^sh < 2^62, sh <= 37)
             * and each lane multiplies it by its int8 value: (p 2^sh) v = (p v) 2^sh exactly, one shifter a
             * beat instead of 16 (about 5k LUTs). */
            const ap_int<64> ps = ap_int<64>(p) << sh;
            for (int k = 0; k < (int) KV_LANES; k++) {
                const ap_int<72> pv = ps * ap_int<8>(kv_val(beat, k));
#pragma HLS BIND_OP variable = pv op = mul impl = dsp
                acc[i0 + k] += ap_int<80>(pv);
            }
#else
            for (int k = 0; k < (int) KV_LANES; k++) {
                acc[i0 + k] += ap_int<80>(ap_int<44>(p) * ap_int<44>(kv_val(beat, k))) << sh;
            }
#endif
        }
        if (qb + 1 == REC_BEATS) {
            qb = 0;
            t++;
        } else {
            qb++;
        }
    }
#pragma HLS ARRAY_PARTITION variable = R complete
    ap_uint<33> mx = 0;
OUT:
    for (uint32_t i = 0; i < DIM; i++) {
#pragma HLS PIPELINE II = 1
        const x32_t       ov = sat32<136>(rsh_even<136>(ap_int<136>(acc[i]) * ap_int<136>(R[i / HEAD]), 56 + 32 - X_FRAC));
        const ap_uint<33> mm = i % 32 == 0 ? ap_uint<33>(0) : mx;
        const ap_uint<33> a  = mag<33>(ov);
        const ap_uint<33> nm = a > mm ? a : mm;
        g_o[i]               = ov;
        mx                   = nm;
        if (i % 32 == 31) {
            oe[i / 32] = blk_exp<33, KV_TOP>(nm, -X_FRAC);
        }
    }
}

/* ---- SwiGLU (soc_eng_sigmoid_lut, soc_eng_swiglu_a16) ---- */
static ap_uint<25> sigmoid(x32_t g) {
    const int        fb = X_FRAC - SIG_STEP;
    const ap_int<40> x  = ap_int<40>(g) + (ap_int<40>(16) << X_FRAC);
    if (x < 0) {
        return 0;
    }
    const ap_int<40> i = x >> fb;
    if (i >= SIG_N) {
        return ENG_SIG_LAST;
    }
    /* the table holds entries 0 .. SIG_N - 1 (a power of two deep); entry SIG_N is ENG_SIG_LAST */
    const ap_int<40> f = x & ((1 << fb) - 1), lo = ENG_SIG[(uint32_t) i];
    const ap_int<40> hi = i + 1 == SIG_N ? ap_int<40>(ENG_SIG_LAST) : ap_int<40>(ENG_SIG[(uint32_t) i + 1]);
    return ap_uint<25>(lo + rsh_even<64>(ap_int<64>(hi - lo) * f, fb));
}

/* ---- the GEMV results' sink (#125): the per-element work of the step after each GEMV, one result a cycle.
 * Its mode parameter must not be named sink: the core's dataflow process sink_out once was sink, HLS renamed
 * this port to sink_x for the clash and tied it to 0 in RTL (every GEMV a T32 sink: co-simulation and the
 * board wrong from V on, C simulation exact)
 * as the core produces it ---- */
void engine_sink(uint32_t mode, uint32_t rows, hls::stream<ap_uint<32> > & res_s) {
    ap_uint<72> ss = 0;
    ap_uint<33> mv = 0;
    ap_uint<90> my = 0;
SINK:
    for (uint32_t r = 0; r < rows; r++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 288 max = 768
        const x32_t v = x32_t(res_s.read());
        if (mode == SOC_SINK_T32 || mode == SOC_SINK_V) {
            g_t32[r] = v;
        }
        if (mode == SOC_SINK_V) {
            const ap_uint<33> m  = r % 32 == 0 ? ap_uint<33>(0) : mv;
            const ap_uint<33> a  = mag<33>(v);
            const ap_uint<33> nm = a > m ? a : m;
            mv                   = nm;
            if (r % 32 == 31) {
                g_vexp[r / 32] = blk_exp<33, KV_TOP>(nm, -X_FRAC);
            }
        }
        if (mode == SOC_SINK_GATE) {
            g_g[r] = v;
        }
        if (mode == SOC_SINK_SWIGLU) {
            const x32_t       gi = g_g[r];
            const ap_int<90>  y  = ap_int<90>(gi) * ap_int<90>(sigmoid(gi)) * ap_int<90>(v);
            const ap_uint<90> m  = r % 32 == 0 ? ap_uint<90>(0) : my;
            const ap_uint<90> a  = mag<90>(y);
            const ap_uint<90> nm = a > m ? a : m;
            g_y90[r]             = y;
            my                   = nm;
            if (r % 32 == 31) {
                g_swexp[r / 32] = blk_exp<90, 15>(nm, -(2 * X_FRAC + 24));
            }
        }
        if (mode == SOC_SINK_RESID) {
            const x32_t nx = sat32<34>(ap_int<34>(g_x[r]) + ap_int<34>(v));
            g_x[r]         = nx;
            ss += ap_uint<72>(ap_int<64>(nx) * ap_int<64>(nx));
        }
    }
    if (mode == SOC_SINK_RESID) {
        g_ss[0] = ss;
    }
}

/* ---- the model image header (soc_eng_parse_image's checks) ---- */
struct header_t {
    uint32_t layers, vocab, eps, image_bytes, embd, out_norm, wout;
    uint32_t layer[SOC_V3_MAX_LAYERS][SOC_V3_LAYER_BLOCKS];
};

static bool block_ok(uint32_t off, uint64_t sz, uint32_t image_bytes) {
    return off % SOC_ACCEL_ALIGN == 0 && off >= 512u && (uint64_t) off + sz <= image_bytes;
}

static uint32_t read_header(const soc_beat_t * mem, uint32_t image, header_t & h) {
    static const char magic[9] = SOC_V3_MODEL_MAGIC;
    bool              ok       = true;
    for (int i = 0; i < 2; i++) {
        uint32_t want = 0;
        for (int k = 0; k < 4; k++) {
            want |= (uint32_t) (uint8_t) magic[4 * i + k] << (8 * k);
        }
        ok = ok && rd32(mem, image + 4 * i) == want;
    }
    const uint32_t version = rd32(mem, image + 8), design = rd32(mem, image + 12), fmt = rd32(mem, image + 16);
    h.layers = rd32(mem, image + 20);
    ok       = ok && version == SOC_V3_MODEL_VERSION && design == core_design() && fmt == core_fmt() && h.layers >= 1 &&
         h.layers <= SOC_V3_MAX_LAYERS && rd32(mem, image + 24) == DIM && rd32(mem, image + 28) == FFN &&
         rd32(mem, image + 32) == HEADS && rd32(mem, image + 36) == HEAD && rd32(mem, image + 40) == CTX;
    h.vocab       = rd32(mem, image + 44);
    h.eps         = rd32(mem, image + 48);
    h.image_bytes = rd32(mem, image + 52);
    h.embd = rd32(mem, image + 56), h.out_norm = rd32(mem, image + 60), h.wout = rd32(mem, image + 64);
    ok = ok && h.vocab >= 1 && h.vocab <= SOC_V3_VOCAB && h.eps == 2748779u;
    for (uint32_t a = 284; a < 512; a += 4) {
        ok = ok && rd32(mem, image + a) == 0; /* reserved */
    }
    const uint64_t r288 = core_record_bytes(DIM), r768 = core_record_bytes(FFN);
    ok = ok && block_ok(h.embd, (uint64_t) h.vocab * r288, h.image_bytes) && block_ok(h.out_norm, 4u * DIM, h.image_bytes) &&
         block_ok(h.wout, (uint64_t) h.vocab * r288, h.image_bytes);
    for (uint32_t l = 0; l < SOC_V3_MAX_LAYERS; l++) {
        for (uint32_t k = 0; k < SOC_V3_LAYER_BLOCKS; k++) {
            const uint32_t off = rd32(mem, image + 68 + 4 * (SOC_V3_LAYER_BLOCKS * l + k));
            const uint64_t sz  = k < 2 ? 4u * DIM : k < 6 ? (uint64_t) DIM * r288 : k < 8 ? (uint64_t) FFN * r288 : (uint64_t) DIM * r768;
            h.layer[l][k]      = off;
            ok                 = ok && (l < h.layers ? block_ok(off, sz, h.image_bytes) : off == 0);
        }
    }
    return ok ? SOC_ACCEL_OK : SOC_ACCEL_ERR_MODEL;
}

/* ---- every job ---- */
#define MAX_GEMVS (7u * SOC_V3_MAX_LAYERS + 1u)

/* The weight reader (#125): every GEMV's weight records of the job, in the order the GEMVs run, from its
 * own AXI master into wq. It runs ahead of the GEMVs as far as wq's depth, so the DDR streams weights
 * during the element loops and each GEMV's first beats are already on chip. */
static void weight_reader(const soc_beat_t * memw, const uint32_t addr[MAX_GEMVS], const uint32_t beats[MAX_GEMVS], uint32_t n,
                          hls::stream<soc_beat_t> & wq) {
READER:
    for (uint32_t g = 0; g < n; g++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 43
        const uint32_t a = addr[g], nb = beats[g];
    READ_W:
        for (uint32_t i = 0; i < nb; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 45056
            wq.write(memw[a + i]);
        }
    }
}

/* Everything but the weight reads, in order (soc_eng_forward). norm: attn_norm, ffn_norm per layer, then
 * out_norm, byte addresses. */
static void compute(soc_beat_t * mem, hls::stream<soc_beat_t> & wq, bool token_job, uint32_t rows, uint32_t cols, uint32_t act,
                    uint32_t res, uint32_t layers, uint32_t vocab, uint32_t eps, uint32_t embd_row, uint32_t kv_addr,
                    const uint32_t norm[2 * SOC_V3_MAX_LAYERS + 1]) {
    if (!token_job) { /* the standalone job: FP32 results to DDR, on the same core_gemv instance */
        core_load_act(mem, act, cols);
        core_gemv(mem, wq, rows, cols, true, res, SOC_SINK_T32, false);
        return;
    }
    const uint32_t     pos = cols;
    static ap_uint<24> nw[DIM];
    static ap_int<8>   exps[SOC_V3_MAX_BLOCKS], ke[SOC_V3_MAX_BLOCKS], qe[SOC_V3_MAX_BLOCKS], oe[SOC_V3_MAX_BLOCKS];
    static ap_int<16>  vals[SOC_V3_MAX_COLS];
#pragma HLS ARRAY_PARTITION variable = exps complete
#pragma HLS ARRAY_PARTITION variable = ke complete
#pragma HLS ARRAY_PARTITION variable = qe complete
#pragma HLS ARRAY_PARTITION variable = oe complete
#pragma HLS ARRAY_PARTITION variable = vals cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = nw cyclic factor = 4
    core_embed(mem, embd_row, g_x);
    sumsq_x();
LAYERS:
    for (uint32_t l = 0; l < layers; l++) {
        const uint32_t kbase = (uint32_t) SOC_V3_KV_KR((uint64_t) kv_addr, l, 0, KVB), vbase = (uint32_t) SOC_V3_KV_VR((uint64_t) kv_addr, l, 0, KVB);
        load_norm(mem, norm[2 * l], nw);
        rmsnorm(nw, eps, exps, vals);
        core_set_act(DIM, exps, vals);
        core_gemv(mem, wq, DIM, DIM, false, 0, SOC_SINK_T32, true); /* k */
        rope(pos, ke);
        write_record(mem, kbase + pos * KVB, ke);
        core_gemv(mem, wq, DIM, DIM, false, 0, SOC_SINK_V, true); /* v */
    VEXP:
        for (uint32_t b = 0; b < DIM / 32; b++) {
#pragma HLS PIPELINE II = 1
            ke[b] = g_vexp[b];
        }
        write_record(mem, vbase + pos * KVB, ke);
        core_gemv(mem, wq, DIM, DIM, false, 0, SOC_SINK_T32, true); /* q */
        rope(pos, qe);
        attention(mem, kbase, vbase, pos + 1, qe, oe);
        blk_vals<33, KV_TOP, 8, x32_t>(DIM, g_o, -X_FRAC, oe, vals); /* the o projection's input */
        core_set_act(DIM, oe, vals);
        core_gemv(mem, wq, DIM, DIM, false, 0, SOC_SINK_RESID, true); /* o, into the residual */
        load_norm(mem, norm[2 * l + 1], nw);
        rmsnorm(nw, eps, exps, vals);
        core_set_act(DIM, exps, vals);
        core_gemv(mem, wq, FFN, DIM, false, 0, SOC_SINK_GATE, true);
        core_gemv(mem, wq, FFN, DIM, false, 0, SOC_SINK_SWIGLU, true); /* up, and SwiGLU */
    SWEXP:
        for (uint32_t b = 0; b < FFN / 32; b++) {
#pragma HLS PIPELINE II = 1
            exps[b] = g_swexp[b];
        }
        blk_vals<90, 15, 8, ap_int<90> >(FFN, g_y90, -(2 * X_FRAC + 24), exps, vals);
        core_set_act(FFN, exps, vals);
        core_gemv(mem, wq, DIM, FFN, false, 0, SOC_SINK_RESID, true); /* down, into the residual */
    }
    load_norm(mem, norm[2 * SOC_V3_MAX_LAYERS], nw);
    rmsnorm(nw, eps, exps, vals);
    core_set_act(DIM, exps, vals);
    core_gemv(mem, wq, vocab, DIM, true, res, SOC_SINK_T32, true);
}

static void run_job(soc_beat_t * mem, soc_beat_t * memw, const uint32_t waddr[MAX_GEMVS], const uint32_t wbeats[MAX_GEMVS], uint32_t ng,
                    bool token_job, uint32_t rows, uint32_t cols, uint32_t act, uint32_t res, uint32_t layers, uint32_t vocab,
                    uint32_t eps, uint32_t embd_row, uint32_t kv_addr, const uint32_t norm[2 * SOC_V3_MAX_LAYERS + 1]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<soc_beat_t> wq("wq");
#pragma HLS STREAM variable = wq depth = SOC_GEMV_WQ_DEPTH
    weight_reader(memw, waddr, wbeats, ng, wq);
    compute(mem, wq, token_job, rows, cols, act, res, layers, vocab, eps, embd_row, kv_addr, norm);
}

uint32_t soc_engine_job(soc_beat_t * mem, soc_beat_t * memw, bool token_job, uint32_t rows, uint32_t cols, uint32_t w, uint32_t act,
                        uint32_t res) {
#pragma HLS ARRAY_PARTITION variable = g_t32 cyclic factor = 16
#pragma HLS ARRAY_PARTITION variable = g_o cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = g_y92 cyclic factor = 8
#pragma HLS ARRAY_PARTITION variable = g_y90 cyclic factor = 8
#pragma HLS BIND_STORAGE variable = g_vexp type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = g_swexp type = ram_1p impl = lutram
#pragma HLS BIND_STORAGE variable = g_ss type = ram_1p impl = lutram
    static uint32_t waddr[MAX_GEMVS], wbeats[MAX_GEMVS], norm[2 * SOC_V3_MAX_LAYERS + 1];
    uint32_t        ng = 0, layers = 0, vocab = 0, eps = 0, embd_row = 0;
    if (!token_job) {
        waddr[0]  = w / BEAT;
        wbeats[0] = rows * (core_record_bytes(cols) / BEAT);
        ng        = 1;
    } else {
        const uint32_t token = rows, image_addr = w;
        header_t       h;
        if (read_header(mem, image_addr, h) != SOC_ACCEL_OK) {
            return SOC_ACCEL_ERR_MODEL;
        }
        if ((uint64_t) image_addr + h.image_bytes > SOC_ACCEL_DDR_TOP) {
            return SOC_ACCEL_ERR_RANGE;
        }
        if (token >= h.vocab) {
            return SOC_ACCEL_ERR_ROWS;
        }
        const uint32_t r288 = core_record_bytes(DIM) / BEAT, r768 = core_record_bytes(FFN) / BEAT;
        static const uint8_t order[7] = { SOC_V3_WK, SOC_V3_WV, SOC_V3_WQ, SOC_V3_WO, SOC_V3_WGATE, SOC_V3_WUP, SOC_V3_WDOWN };
    LISTS:
        for (uint32_t l = 0; l < h.layers; l++) {
            for (uint32_t k = 0; k < 7; k++) {
                const uint32_t b = order[k];
                waddr[ng]        = (image_addr + h.layer[l][b]) / BEAT;
                wbeats[ng]       = b == SOC_V3_WGATE || b == SOC_V3_WUP ? FFN * r288 : b == SOC_V3_WDOWN ? DIM * r768 : DIM * r288;
                ng++;
            }
            norm[2 * l]     = image_addr + h.layer[l][SOC_V3_ATTN_NORM];
            norm[2 * l + 1] = image_addr + h.layer[l][SOC_V3_FFN_NORM];
        }
        waddr[ng]                    = (image_addr + h.wout) / BEAT;
        wbeats[ng]                   = h.vocab * r288;
        ng++;
        norm[2 * SOC_V3_MAX_LAYERS] = image_addr + h.out_norm;
        layers = h.layers, vocab = h.vocab, eps = h.eps;
        embd_row = image_addr + h.embd + token * core_record_bytes(DIM);
    }
    run_job(mem, memw, waddr, wbeats, ng, token_job, rows, cols, act, res, layers, vocab, eps, embd_row, act, norm);
    return SOC_ACCEL_OK;
}
