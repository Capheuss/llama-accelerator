/* The whole-model engine (#81 Part B): the token job of INTERFACE.md 11.5, bit exact with soc_eng_forward
 * (soc/golden/engine.c). Shared by every v3 design: the GEMVs and the embedding decode go through the
 * design's hooks (engine_core.h); everything else is here. Fixed point throughout; formats and their
 * reasoning: README.md. */
#include "engine_core.h"

#include "engine_tables.h" /* generated: gen_tables.c */

#define DIM    SOC_V3_DIM
#define FFN    SOC_V3_FFN
#define HEADS  SOC_V3_HEADS
#define HEAD   SOC_V3_HEAD
#define CTX    SOC_V3_CTX
#define PAIRS  (HEAD / 2)
#define BEAT   16u
#define KVB    SOC_V3_KV_RECORD_BYTES /* 592 */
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

/* ---- A16 from exact values (soc_a16_from_exact) ---- */
/* n values v[i] x 2^unit (W bits) into exps / vals: per block the smallest exponent in -32 .. 8 at which
 * every value rounds into +-32767, saturating only at 8. */
template <int W>
static void a16_from(uint32_t n, const ap_int<W> * v, int unit, ap_int<8> exps[SOC_V3_MAX_BLOCKS],
                     ap_int<16> vals[SOC_V3_MAX_COLS]) {
A16_BLOCK:
    for (uint32_t b = 0; b < n / 32; b++) {
        ap_uint<W> mx = 0;
        for (int j = 0; j < 32; j++) {
            const ap_int<W>  x = v[32 * b + j];
            const ap_uint<W> a = x < 0 ? ap_uint<W>(-x) : ap_uint<W>(x);
            mx                 = a > mx ? a : mx;
        }
        int e = SOC_A16_EXP_MIN;
        if (mx != 0) {
            int p = 0;
            for (int i = 0; i < W; i++) {
                if (mx[i]) {
                    p = i;
                }
            }
            e = p + 1 + unit - 15;
            e = e < SOC_A16_EXP_MIN ? SOC_A16_EXP_MIN : e;
            if (e <= SOC_A16_EXP_MAX && rsh_even<W + 1>(ap_int<W + 1>(mx), e - unit) > SOC_A16_VAL_MAX) {
                e++;
            }
            e = e > SOC_A16_EXP_MAX ? SOC_A16_EXP_MAX : e;
        }
        exps[b] = e;
        for (int j = 0; j < 32; j++) {
            ap_int<W> q = rsh_even<W>(v[32 * b + j], e - unit);
            q           = q > SOC_A16_VAL_MAX ? ap_int<W>(SOC_A16_VAL_MAX) : q < -SOC_A16_VAL_MAX ? ap_int<W>(-SOC_A16_VAL_MAX) : q;
            vals[32 * b + j] = ap_int<16>(q);
        }
    }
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
        const soc_beat_t b = mem[addr / BEAT + q];
        for (int k = 0; k < 4; k++) {
            w[4 * q + k] = b(32 * k + 23, 32 * k);
        }
    }
}

static void rmsnorm(const x32_t x[DIM], const ap_uint<24> w[DIM], uint32_t eps_u38, ap_int<8> exps[SOC_V3_MAX_BLOCKS],
                    ap_int<16> vals[SOC_V3_MAX_COLS]) {
    ap_uint<72> ss = 0;
SUMSQ:
    for (uint32_t i = 0; i < DIM; i++) {
        ss += ap_uint<72>(ap_int<64>(x[i]) * ap_int<64>(x[i]));
    }
    const ap_uint<72> T = ss + ap_uint<72>(DIM) * eps_u38;
    const ap_uint<96> Q = div96(ap_uint<96>(DIM) << 86, T);
    const ap_uint<48> s = isqrt96(Q);
    const ap_uint<36> r = ap_uint<36>(s) + ((Q - ap_uint<96>(s) * s > s) ? 1 : 0);
    ap_int<92>        y[DIM];
NORM_Y:
    for (uint32_t i = 0; i < DIM; i++) {
        y[i] = ap_int<92>(x[i]) * ap_int<92>(r) * ap_int<92>(w[i]);
    }
    a16_from<92>(DIM, y, -(X_FRAC + 24 + 21), exps, vals);
}

/* ---- RoPE (soc_eng_rope), q and k in one call: one instance, one copy of the table ---- */
static void rope2(x32_t q[DIM], x32_t k[DIM], uint32_t pos) {
ROPE:
    for (uint32_t h = 0; h < HEADS; h++) {
        for (uint32_t i = 0; i < PAIRS; i++) {
            const ap_int<64> c = ENG_ROPE[(pos * PAIRS + i) * 2], s = ENG_ROPE[(pos * PAIRS + i) * 2 + 1];
            for (int v = 0; v < 2; v++) {
                x32_t *          x = v ? k : q;
                const ap_int<64> a = x[HEAD * h + 2 * i], b = x[HEAD * h + 2 * i + 1];
                x[HEAD * h + 2 * i]     = sat32<64>(rsh_even<64>(a * c - b * s, 16));
                x[HEAD * h + 2 * i + 1] = sat32<64>(rsh_even<64>(a * s + b * c, 16));
            }
        }
    }
}

/* ---- KV records (soc_eng_kv_record): X32 as A16 ---- */
static void x32_a16(uint32_t n, const x32_t * x, ap_int<8> exps[SOC_V3_MAX_BLOCKS], ap_int<16> vals[SOC_V3_MAX_COLS]) {
    ap_int<33> v[SOC_V3_MAX_COLS];
    for (uint32_t i = 0; i < n; i++) {
        v[i] = x[i];
    }
    a16_from<33>(n, v, -X_FRAC, exps, vals);
}

/* A KV record is 37 beats: the exponent beat, then 36 beats of 8 values. Both loops are pipelined at one
 * beat per cycle over consecutive addresses, so each record is one AXI burst (not 37 single reads). */
#define REC_BEATS (1u + DIM / 8)

static void write_record(soc_beat_t * mem, uint32_t addr, const ap_int<8> exps[SOC_V3_MAX_BLOCKS],
                         const ap_int<16> vals[SOC_V3_MAX_COLS]) {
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
            for (int k = 0; k < 8; k++) {
                beat(16 * k + 15, 16 * k) = ap_uint<16>(vals[8 * (q - 1) + k]);
            }
        }
        mem[base + q] = beat;
    }
}

static void read_record(const soc_beat_t * mem, uint32_t addr, ap_int<8> exps[DIM / 32], ap_int<16> vals[DIM]) {
    const uint32_t base = addr / BEAT;
READ_REC:
    for (uint32_t q = 0; q < REC_BEATS; q++) {
#pragma HLS PIPELINE II = 1
        const soc_beat_t beat = mem[base + q];
        if (q == 0) {
            for (int b = 0; b < (int) (DIM / 32); b++) {
                exps[b] = beat(8 * b + 7, 8 * b);
            }
        } else {
            for (int k = 0; k < 8; k++) {
                vals[8 * (q - 1) + k] = beat(16 * k + 15, 16 * k);
            }
        }
    }
}

/* ---- attention (soc_eng_attention) ---- */
static void attention(const soc_beat_t * mem, uint32_t kbase, uint32_t vbase, uint32_t n, const x32_t q[DIM], x32_t out[DIM]) {
    ap_int<8>  qe[SOC_V3_MAX_BLOCKS], ke[DIM / 32];
    ap_int<16> qv[SOC_V3_MAX_COLS], kv[DIM];
#pragma HLS ARRAY_PARTITION variable = ke complete
#pragma HLS ARRAY_PARTITION variable = kv cyclic factor = 8
    x32_a16(DIM, q, qe, qv);
    static x32_t       sc[HEADS][CTX];
    static ap_uint<25> pr[HEADS][CTX];
    x32_t              m[HEADS];
    for (uint32_t h = 0; h < HEADS; h++) {
        m[h] = x32_t(INT32_MIN);
    }
SCORES:
    for (uint32_t t = 0; t < n; t++) {
        read_record(mem, kbase + t * KVB, ke, kv);
        for (uint32_t h = 0; h < HEADS; h++) {
            ap_int<96> dot = 0;
            for (uint32_t d = 0; d < HEAD; d++) {
                const uint32_t i  = HEAD * h + d;
                const int      sh = int(qe[i / 32]) + int(ke[i / 32]) + 64; /* 0 .. 58 for values from X32 */
                dot += ap_int<96>(ap_int<32>(qv[i]) * ap_int<32>(kv[i])) << sh;
            }
            const x32_t s = sat32<128>(rsh_even<128>(ap_int<128>(dot) * ap_int<128>(QK_SCALE), 64 + 32 - X_FRAC));
            sc[h][t]      = s;
            m[h]          = s > m[h] ? s : m[h];
        }
    }
    ap_uint<64> S[HEADS], R[HEADS];
SOFTMAX:
    for (uint32_t h = 0; h < HEADS; h++) {
        S[h] = 0;
        for (uint32_t t = 0; t < n; t++) {
            const ap_int<64> dd = ap_int<64>(m[h]) - sc[h][t];
            const ap_int<96> z  = rsh_even<96>(ap_int<96>(dd) * ap_int<96>(LOG2E), X_FRAC + 30 - EXP_BITS);
            const ap_int<96> shf = z >> EXP_BITS;
            const uint32_t   tv  = ENG_EXP2[(uint32_t) (z & ((1 << EXP_BITS) - 1))];
            const ap_uint<25> p  = shf > 40 ? ap_uint<25>(0) : ap_uint<25>(rsh_even<40>(ap_int<40>(tv), (int) shf));
            pr[h][t]             = p;
            S[h] += p;
        }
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
    ap_int<100> acc[DIM];
    for (uint32_t i = 0; i < DIM; i++) {
        acc[i] = 0;
    }
WEIGHTED:
    for (uint32_t t = 0; t < n; t++) {
        read_record(mem, vbase + t * KVB, ke, kv);
        for (uint32_t i = 0; i < DIM; i++) {
            acc[i] += ap_int<100>(ap_int<44>(pr[i / HEAD][t]) * ap_int<44>(kv[i])) << (int(ke[i / 32]) + 32);
        }
    }
    for (uint32_t i = 0; i < DIM; i++) {
        out[i] = sat32<136>(rsh_even<136>(ap_int<136>(acc[i]) * ap_int<136>(R[i / HEAD]), 56 + 32 - X_FRAC));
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

static void swiglu(const ap_uint<32> g[FFN], const ap_uint<32> u[FFN], ap_int<8> exps[SOC_V3_MAX_BLOCKS],
                   ap_int<16> vals[SOC_V3_MAX_COLS]) {
    ap_int<90> y[FFN];
SWIGLU:
    for (uint32_t i = 0; i < FFN; i++) {
        const x32_t gi = x32_t(g[i]);
        y[i]           = ap_int<90>(gi) * ap_int<90>(sigmoid(gi)) * ap_int<90>(x32_t(u[i]));
    }
    a16_from<90>(FFN, y, -(2 * X_FRAC + 24), exps, vals);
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

/* ---- every job: the standalone GEMV job, or the token job (soc_eng_forward) ---- */
uint32_t soc_engine_job(soc_beat_t * mem, bool token_job, uint32_t rows, uint32_t cols, uint32_t w, uint32_t act, uint32_t res) {
    static ap_uint<32> t32[SOC_V3_MAX_COLS];
    if (!token_job) { /* the standalone job: FP32 results to DDR, on the same core_gemv instance */
        core_load_act(mem, act, cols);
        core_gemv(mem, w, rows, cols, true, res, t32, false);
        return SOC_ACCEL_OK;
    }
    const uint32_t token = rows, pos = cols, image_addr = w, kv_addr = act, logits_addr = res;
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
    const uint32_t     r288 = core_record_bytes(DIM);
    static x32_t       x[DIM], q[DIM], k[DIM], vv[DIM], o[DIM];
    static ap_uint<32> g[FFN], u[FFN];
    static ap_uint<24> nw[DIM];
    static ap_int<8>   exps[SOC_V3_MAX_BLOCKS];
    static ap_int<16>  vals[SOC_V3_MAX_COLS];
#pragma HLS ARRAY_PARTITION variable = exps complete
#pragma HLS ARRAY_PARTITION variable = vals cyclic factor = 8
    core_embed(mem, image_addr + h.embd + token * r288, x);
LAYERS:
    for (uint32_t l = 0; l < h.layers; l++) {
        const uint32_t * L     = h.layer[l];
        const uint32_t   kbase = (uint32_t) SOC_V3_KV_K((uint64_t) kv_addr, l, 0), vbase = (uint32_t) SOC_V3_KV_V((uint64_t) kv_addr, l, 0);
        load_norm(mem, image_addr + L[SOC_V3_ATTN_NORM], nw);
        rmsnorm(x, nw, h.eps, exps, vals);
        core_set_act(DIM, exps, vals);
        core_gemv(mem, image_addr + L[SOC_V3_WQ], DIM, DIM, false, 0, t32, true);
        for (uint32_t i = 0; i < DIM; i++) {
            q[i] = x32_t(t32[i]);
        }
        core_gemv(mem, image_addr + L[SOC_V3_WK], DIM, DIM, false, 0, t32, true);
        for (uint32_t i = 0; i < DIM; i++) {
            k[i] = x32_t(t32[i]);
        }
        core_gemv(mem, image_addr + L[SOC_V3_WV], DIM, DIM, false, 0, t32, true);
        for (uint32_t i = 0; i < DIM; i++) {
            vv[i] = x32_t(t32[i]);
        }
        rope2(q, k, pos);
        x32_a16(DIM, k, exps, vals);
        write_record(mem, kbase + pos * KVB, exps, vals);
        x32_a16(DIM, vv, exps, vals);
        write_record(mem, vbase + pos * KVB, exps, vals);
        attention(mem, kbase, vbase, pos + 1, q, o);
        x32_a16(DIM, o, exps, vals); /* the o projection's input */
        core_set_act(DIM, exps, vals);
        core_gemv(mem, image_addr + L[SOC_V3_WO], DIM, DIM, false, 0, t32, true);
        for (uint32_t i = 0; i < DIM; i++) {
            x[i] = sat32<34>(ap_int<34>(x[i]) + ap_int<34>(x32_t(t32[i])));
        }
        load_norm(mem, image_addr + L[SOC_V3_FFN_NORM], nw);
        rmsnorm(x, nw, h.eps, exps, vals);
        core_set_act(DIM, exps, vals);
        core_gemv(mem, image_addr + L[SOC_V3_WGATE], FFN, DIM, false, 0, g, true);
        core_gemv(mem, image_addr + L[SOC_V3_WUP], FFN, DIM, false, 0, u, true);
        swiglu(g, u, exps, vals);
        core_set_act(FFN, exps, vals);
        core_gemv(mem, image_addr + L[SOC_V3_WDOWN], DIM, FFN, false, 0, t32, true);
        for (uint32_t i = 0; i < DIM; i++) {
            x[i] = sat32<34>(ap_int<34>(x[i]) + ap_int<34>(x32_t(t32[i])));
        }
    }
    load_norm(mem, image_addr + h.out_norm, nw);
    rmsnorm(x, nw, h.eps, exps, vals);
    core_set_act(DIM, exps, vals);
    core_gemv(mem, image_addr + h.wout, h.vocab, DIM, true, logits_addr, t32, true);
    return SOC_ACCEL_OK;
}
