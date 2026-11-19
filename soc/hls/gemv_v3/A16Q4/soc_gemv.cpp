/* GEMV accelerator v3, A16Q4 design (#81): y[r] = w[r] . a, Q4_0 weight records x A16 activation records,
 * FP32 results. Exact: every block term is an integer in units of 2^-56, summed in a 112-bit accumulator
 * and rounded once to FP32 (nearest even), so the result is the correctly rounded dot product, bit exact
 * with soc_gemv_row_exact_a16() whatever the summation order. No floating point anywhere.
 *
 * Purpose-built for accel-lm-5M and tiny-lm-8M (soc_accel_v3.h): up to 768 columns, 4,096 rows, one
 * activation vector per job. The code keeps NVEC general, so a larger SOC_V3_MAX_VECS rebuilds as is.
 *
 * Structure (one job of `vecs` activation vectors, 1 .. SOC_V3_MAX_VECS), v2's dataflow shape:
 *   check the job, write HW_VERSION and HW_CAPS (soc_accel_v3.h)
 *   load the vecs A16 records into local memory: block exponents, and each block's 32 int16 values
 *   dataflow over the weight span, one 128-bit beat per cycle, the weights read once for all vectors:
 *     read_weights   stream the span from mem, split scale beats from value beats
 *     expand_scales  one decoded FP16 weight scale (significand, exponent, sign, Inf/NaN) per block
 *     mac            one block (one value beat) per cycle: for every vector, 32 int4 x int16 products,
 *                    their sum times the weight significand, shifted by both exponents into the row's
 *                    112-bit accumulator
 *     finish         per row, one vector per cycle: round the accumulator to FP32 (or the quiet NaN)
 *     write_results  v2's: 256 rows of every vector collected on chip, then one burst per vector
 */
#include "soc_gemv.h"

#include "engine_core.h"

#include <hls_stream.h>

#define NVEC        SOC_V3_MAX_VECS
#define MAX_BLOCKS  SOC_V3_MAX_BLOCKS
#define BEAT_BYTES  16u
#define MAX_SBEATS  (SOC_ACCEL_SCALE_BYTES(SOC_V3_MAX_COLS) / BEAT_BYTES) /* weight scale beats per record */
#define SCALES_PER_BEAT 8u
#define EXPS_PER_BEAT   16u
#define SCALE_S_DEPTH   (MAX_SBEATS + 4)
#define SOC_GEMV_RES_S_DEPTH (NVEC * SOC_GEMV_CR_BEATS)
/* One term < 2^103 for Q4_0 x A16 (gemv_exact.c), so |sum| < 2^108 at 24 blocks: 109 bits signed. */
#define ACC_BITS 109
#if SOC_V3_MAX_BLOCKS > 32
#    error "ACC_BITS assumes at most 32 blocks"
#endif
#define EXP_BIAS (-SOC_A16_EXP_MIN) /* activation exponent + 32 = its shift, 0 .. 40 */

typedef ap_int<ACC_BITS> acc_t;

/* A decoded FP16 weight scale: value = (-1)^neg x m x 2^(e - 24), as gemv_exact.c's fp16_parts. */
struct wscale_t {
    ap_uint<11> m;
    ap_uint<5>  e;
    ap_uint<1>  neg;
    ap_uint<1>  inf; /* exponent 31: Inf or NaN, outside the domain */
};

/* One row's accumulators and NaN flags, all vectors. */
struct lanes_t {
    acc_t       acc[NVEC];
    bool        nan[NVEC];
};

static wscale_t decode_scale(ap_uint<16> h) {
#pragma HLS INLINE
    const ap_uint<5>  exp = h(14, 10);
    const ap_uint<10> man = h(9, 0);
    wscale_t          s;
    const ap_uint<1> normal = exp != 0;
    s.m   = (normal, man);  /* hidden bit, then the fraction */
    s.e   = exp - normal;   /* exp - 1, or 0 for a subnormal */
    s.neg = h[15];
    s.inf = exp == 31;
    return s;
}

/* Integer dot product of one Q4_0 block (16 bytes: element j in byte j % 16, low nibble for j < 16,
 * high for j >= 16, value nibble - 8) with 32 int16 values (four beats of 8). |result| <= 2^23, and +2^23
 * (all -8 x -32768) needs the 25th bit.
 * No multipliers: with the nibble's bits u0..u3, nibble - 8 = u0 + 2 u1 + 4 u2 - 8 (1 - u3), so the dot
 * product is P0 + 2 P1 + 4 P2 - 8 N3, each a sum of the activations its bit selects (N3: where u3 is 0).
 * Four gated 32-input adder trees, all in LUTs, and the DSPs stay free for the engine. */
static ap_int<21> gated_sum32(ap_uint<32> sel, const ap_int<16> y[32]) {
#pragma HLS INLINE
    ap_int<21> t[32];
#pragma HLS ARRAY_PARTITION variable = t complete
    for (int j = 0; j < 32; j++) {
#pragma HLS UNROLL
        t[j] = sel[j] ? ap_int<21>(y[j]) : ap_int<21>(0);
    }
    for (int n = 16; n >= 1; n /= 2) { /* balanced tree: |sum| <= 32 x 32768 = 2^20 */
#pragma HLS UNROLL
        for (int k = 0; k < n; k++) {
#pragma HLS UNROLL
            t[k] = t[2 * k] + t[2 * k + 1];
        }
    }
    return t[0];
}

static ap_int<25> dot32(soc_beat_t w, const soc_beat_t a[4]) {
#pragma HLS INLINE
    ap_int<16>  y[32];
#pragma HLS ARRAY_PARTITION variable = y complete
    ap_uint<32> u[4];
#pragma HLS ARRAY_PARTITION variable = u complete
    for (int j = 0; j < 32; j++) {
#pragma HLS UNROLL
        const ap_uint<4> nib = j < 16 ? w(8 * j + 3, 8 * j) : w(8 * (j - 16) + 7, 8 * (j - 16) + 4);
        y[j]                 = a[j / 8](16 * (j % 8) + 15, 16 * (j % 8));
        for (int k = 0; k < 4; k++) {
#pragma HLS UNROLL
            u[k][j] = k < 3 ? nib[k] : !nib[3];
        }
    }
    const ap_int<25> p0 = gated_sum32(u[0], y), p1 = gated_sum32(u[1], y), p2 = gated_sum32(u[2], y);
    const ap_int<25> n3 = gated_sum32(u[3], y);
    return p0 + (p1 << 1) + (p2 << 2) - (n3 << 3);
}

/* sum x 2^-56 to FP32 bits, round to nearest even; |sum| < 2^108, so the result is normal. One exit: the
 * rounded value is always computed and NaN / zero / value picked by the final select. An early return for
 * a zero sum once (NVEC = 1, with a 1-bit NaN vector) built RTL in which every row after a zero row read 0;
 * the testbench's sweep mode checks zero and NaN rows followed by ordinary ones. */
static ap_uint<32> to_f32(acc_t sum, bool nan) {
#pragma HLS INLINE
    const bool              zero = sum == 0;
    const bool              neg  = sum < 0;
    const ap_uint<ACC_BITS> mag  = neg ? ap_uint<ACC_BITS>(-sum) : ap_uint<ACC_BITS>(sum);
    ap_uint<7>              p    = 0; /* leading one; 0 for a zero sum, whose bits are not used */
    for (int i = 0; i < ACC_BITS; i++) {
#pragma HLS UNROLL
        if (mag[i]) {
            p = i;
        }
    }
    const ap_uint<7>        shl  = p <= 23 ? ap_uint<7>(23 - p) : ap_uint<7>(0);
    const ap_uint<7>        shr  = p > 23 ? ap_uint<7>(p - 23) : ap_uint<7>(0);
    const ap_uint<ACC_BITS> q    = (mag << shl) >> shr;
    const bool              rbit = shr != 0 && mag[shr - 1];
    const ap_uint<ACC_BITS> mask = shr > 1 ? ap_uint<ACC_BITS>((ap_uint<ACC_BITS>(1) << (shr - 1)) - 1) : ap_uint<ACC_BITS>(0);
    const bool              up   = rbit && ((mag & mask) != 0 || q[0]);
    const ap_uint<25>       m1   = ap_uint<25>(q(23, 0)) + (up ? 1 : 0);
    const bool              carry = m1[24];                  /* rounded up to 2^24: still exact as a float */
    const ap_uint<23>       frac = carry ? ap_uint<23>(0) : ap_uint<23>(m1(22, 0));
    const ap_uint<8>        expf = ap_uint<8>(p + 71 + (carry ? 1 : 0)); /* leading bit 2^(p - 56): field p - 56 + 127 */
    ap_uint<32>             bits;
    bits[31]     = neg;
    bits(30, 23) = expf;
    bits(22, 0)  = frac;
    return nan ? ap_uint<32>(0x7fc00000u) : zero ? ap_uint<32>(0) : bits;
}

/* sum x 2^-56 to X32 (x 2^-19): round(sum x 2^-37), nearest even, saturated; an out-of-domain row gives 0.
 * soc_eng_x32_from_sum in soc/golden/engine.c. Floor shift, then up if the remainder is above half, or
 * half with the floor odd: round half to even on the value itself, the same for either sign. */
static ap_uint<32> to_x32(acc_t sum, bool nan) {
#pragma HLS INLINE
    const acc_t           q    = sum >> 37;
    const ap_uint<37>     rem  = ap_uint<37>(sum(36, 0));
    const ap_uint<37>     half = ap_uint<37>(1) << 36;
    const bool            up   = rem > half || (rem == half && q[0]);
    const ap_int<ACC_BITS> r   = q + (up ? 1 : 0);
    const ap_int<ACC_BITS> hi  = ap_int<ACC_BITS>(INT32_MAX), lo = ap_int<ACC_BITS>(INT32_MIN);
    const ap_int<32>      v    = r > hi ? ap_int<32>(INT32_MAX) : r < lo ? ap_int<32>(INT32_MIN) : ap_int<32>(r);
    return nan ? ap_uint<32>(0) : ap_uint<32>(v);
}

static ap_uint<32> float_bits_zero(void) {
    return 0;
}

/* The vecs A16 records, back to back: ebeats beats of 16 exponents, then 4 beats per block. */
static void load_activation(const soc_beat_t * mem, uint32_t abase, uint32_t vecs, uint32_t ebeats, uint32_t vbeats,
                            soc_beat_t act_v[NVEC][4][MAX_BLOCKS], ap_int<8> act_e[NVEC][MAX_BLOCKS]) {
    const uint32_t rbeats = ebeats + vbeats;
    const uint32_t total  = vecs * rbeats;
    uint32_t       v = 0, pos = 0;
LOAD_ACT:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 5 max = 98
        const soc_beat_t beat = mem[abase + i];
        if (pos < ebeats) {
            for (uint32_t s = 0; s < EXPS_PER_BEAT; s++) {
#pragma HLS UNROLL
                const uint32_t idx = EXPS_PER_BEAT * pos + s;
                if (idx < MAX_BLOCKS) {
                    act_e[v][idx] = beat(8 * s + 7, 8 * s);
                }
            }
        } else {
            const uint32_t q = pos - ebeats;
            act_v[v][q % 4][q / 4] = beat;
        }
        if (pos + 1 == rbeats) {
            pos = 0;
            v++;
        } else {
            pos++;
        }
    }
}

static void read_weights(const soc_beat_t * mem, uint32_t wbase, uint32_t rows, uint32_t sbeats, uint32_t nb,
                         hls::stream<soc_beat_t> & scale_s, hls::stream<soc_beat_t> & value_s) {
    const uint32_t rbeats = sbeats + nb;
    const uint32_t total  = rows * rbeats;
    uint32_t       pos    = 0;
READ_W:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 60000
        const soc_beat_t beat = mem[wbase + i];
        if (pos < sbeats) {
            scale_s.write(beat);
        } else {
            value_s.write(beat);
        }
        pos = pos + 1 == rbeats ? 0 : pos + 1;
    }
}

static void expand_scales(uint32_t rows, uint32_t nb, hls::stream<soc_beat_t> & scale_s, hls::stream<wscale_t> & wsc_s) {
    const uint32_t total = rows * nb;
    uint32_t       b     = 0;
    soc_beat_t     beat  = 0;
EXPAND:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 60000
        const uint32_t s = b % SCALES_PER_BEAT;
        if (s == 0) {
            beat = scale_s.read();
        }
        wsc_s.write(decode_scale(beat(16 * s + 15, 16 * s)));
        b = b + 1 == nb ? 0 : b + 1;
    }
}

static void mac(uint32_t rows, uint32_t nb, hls::stream<soc_beat_t> & value_s, hls::stream<wscale_t> & wsc_s,
                const soc_beat_t act_v[NVEC][4][MAX_BLOCKS], const ap_int<8> act_e[NVEC][MAX_BLOCKS],
                hls::stream<lanes_t> & lane_s) {
    const uint32_t total = rows * nb;
    uint32_t       b     = 0;
    acc_t          acc[NVEC];
#pragma HLS ARRAY_PARTITION variable = acc complete
    bool          nan[NVEC];
#pragma HLS ARRAY_PARTITION variable = nan complete
MAC:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 60000
        const soc_beat_t w  = value_s.read();
        const wscale_t   ws = wsc_s.read();
        lanes_t          out;
        for (uint32_t v = 0; v < NVEC; v++) {
#pragma HLS UNROLL
            soc_beat_t a[4];
#pragma HLS ARRAY_PARTITION variable = a complete
            for (int q = 0; q < 4; q++) {
#pragma HLS UNROLL
                a[q] = act_v[v][q][b];
            }
            const ap_int<9>  ae  = ap_int<9>(act_e[v][b]) + EXP_BIAS; /* in range: 0 .. 40 */
            const bool       bad = ws.inf || ae < 0 || ae > SOC_A16_EXP_MAX + EXP_BIAS;
            const ap_int<25> d   = dot32(w, a);
            ap_int<37>       p   = d * ap_int<12>(ws.m);
            if (ws.neg) {
                p = -p;
            }
            const ap_uint<7> sh = bad ? ap_uint<7>(0) : ap_uint<7>(ws.e + ap_uint<7>(ae));
            const acc_t      t  = acc_t(p) << sh;
            const acc_t      s  = (b == 0 ? acc_t(0) : acc[v]) + t;
            const bool       n  = (b == 0 ? false : nan[v]) || bad;
            acc[v]              = s;
            nan[v]              = n;
            out.acc[v]          = s;
            out.nan[v]          = n;
        }
        if (b + 1 == nb) {
            lane_s.write(out);
        }
        b = b + 1 == nb ? 0 : b + 1;
    }
}

/* Per row: one lanes read, then vecs roundings, one vector per cycle. vecs cycles per row, within the
 * row's sbeats + nb beats of weight stream once a row has at least vecs - 1 blocks. */
/* x32: the engine's rounding (to_x32) in place of the standalone job's FP32 (to_f32). */
static void finish(uint32_t rows, uint32_t vecs, bool x32, hls::stream<lanes_t> & lane_s, hls::stream<ap_uint<32> > & res_s) {
    const uint32_t total = rows * vecs;
    uint32_t       v     = 0;
    lanes_t        l;
FINISH:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 60000
        if (v == 0) {
            l = lane_s.read();
        }
        res_s.write(x32 ? to_x32(l.acc[v], l.nan[v]) : to_f32(l.acc[v], l.nan[v]));
        v = v + 1 == vecs ? 0 : v + 1;
    }
}

/* v2's result writer: up to SOC_GEMV_CR_BEATS beats (4 rows each) of every vector on chip, then one
 * burst per vector into its result array (INTERFACE.md 3.4). */
static void write_results(soc_beat_t * mem, uint32_t rbase, uint32_t rows, uint32_t vecs,
                          hls::stream<ap_uint<32> > & res_s) {
    const uint32_t    rsb = (rows + 3) / 4;
    static soc_beat_t cbuf[NVEC][SOC_GEMV_CR_BEATS];
#pragma HLS ARRAY_PARTITION variable = cbuf complete dim = 1
    ap_uint<32> stage[NVEC][4];
#pragma HLS ARRAY_PARTITION variable = stage complete dim = 0
CHUNK:
    for (uint32_t c = 0; c < rsb; c += SOC_GEMV_CR_BEATS) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1024
        const uint32_t nb   = rsb - c < SOC_GEMV_CR_BEATS ? rsb - c : (uint32_t) SOC_GEMV_CR_BEATS;
        const uint32_t r0   = 4 * c;
        const uint32_t nrow = rows - r0 < 4 * nb ? rows - r0 : 4 * nb;
        uint32_t       q = 0, v = 0, b = 0;
    FILL:
        for (uint32_t i = 0; i < nrow * vecs; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 2048
            const ap_uint<32> f = res_s.read();
            stage[v][q]         = f;
            if (v + 1 == vecs) {
                v = 0;
                if (q == 3 || r0 + 4 * b + q + 1 == rows) {
                    for (uint32_t u = 0; u < NVEC; u++) {
#pragma HLS UNROLL
                        soc_beat_t beat = 0;
                        for (uint32_t t = 0; t < 4; t++) {
#pragma HLS UNROLL
                            const ap_uint<32> x = u == vecs - 1 && t == q ? f : stage[u][t];
                            beat(32 * t + 31, 32 * t) = t <= q ? x : float_bits_zero();
                        }
                        cbuf[u][b] = beat;
                    }
                    b++;
                    q = 0;
                } else {
                    q++;
                }
            } else {
                v++;
            }
        }
    FLUSH_V:
        for (uint32_t u = 0; u < vecs; u++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 8
        FLUSH_B:
            for (uint32_t k = 0; k < nb; k++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN off
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64
                mem[rbase + u * rsb + c + k] = cbuf[u][k];
            }
        }
    }
}

/* The last stage: v2's burst writer to DDR, or (to_array) one result per row into an on-chip array, for
 * the engine's internal vectors (at most SOC_V3_MAX_COLS rows). */
static void sink(soc_beat_t * mem, uint32_t rbase, uint32_t rows, uint32_t vecs, bool to_array,
                 hls::stream<ap_uint<32> > & res_s, ap_uint<32> out[SOC_V3_MAX_COLS]) {
    if (to_array) {
    TO_ARRAY:
        for (uint32_t r = 0; r < rows; r++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 768
            out[r] = res_s.read();
        }
    } else {
        write_results(mem, rbase, rows, vecs, res_s);
    }
}

/* The GEMV datapath, shared by the standalone job and every GEMV of the engine: one instance (INLINE off,
 * called from sequential code), so the engine's GEMVs are this hardware. */
static void run_rows(soc_beat_t * mem, uint32_t rows, uint32_t nb, uint32_t vecs, uint32_t wbase, uint32_t rbase,
                     uint32_t sbeats, const soc_beat_t act_v[NVEC][4][MAX_BLOCKS],
                     const ap_int<8> act_e[NVEC][MAX_BLOCKS], bool x32, bool to_array, ap_uint<32> out[SOC_V3_MAX_COLS]) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
    hls::stream<soc_beat_t>    scale_s("scale_s");
    hls::stream<soc_beat_t>    value_s("value_s");
    hls::stream<wscale_t>      wsc_s("wsc_s");
    hls::stream<lanes_t>       lane_s("lane_s");
    hls::stream<ap_uint<32> >  res_s("res_s");
    /* read_weights pushes a whole row's scale beats before its values: scale_s holds them at any width. */
#pragma HLS STREAM variable = scale_s depth = SCALE_S_DEPTH
#pragma HLS STREAM variable = value_s depth = 64
#pragma HLS STREAM variable = wsc_s depth = 32
#pragma HLS STREAM variable = lane_s depth = 8
#pragma HLS STREAM variable = res_s depth = SOC_GEMV_RES_S_DEPTH
    read_weights(mem, wbase, rows, sbeats, nb, scale_s, value_s);
    expand_scales(rows, nb, scale_s, wsc_s);
    mac(rows, nb, value_s, wsc_s, act_v, act_e, lane_s);
    finish(rows, vecs, x32, lane_s, res_s);
    sink(mem, rbase, rows, vecs, to_array, res_s, out);
}

/* The activation buffer: one A16 record, filled from DDR (standalone job) or by the engine. */
static soc_beat_t act_v[NVEC][4][MAX_BLOCKS];
static ap_int<8>  act_e[NVEC][MAX_BLOCKS];

/* The engine's hooks (soc/hls/gemv_v3/engine/engine_core.h) for this design. */
uint32_t core_design(void) {
    return SOC_V3_DESIGN_A16Q4;
}

uint32_t core_fmt(void) {
    return SOC_FMT_Q4_0;
}

uint32_t core_record_bytes(uint32_t cols) {
    return SOC_Q4_0_RECORD_BYTES(cols);
}

void core_set_act(uint32_t cols, const ap_int<8> exps[MAX_BLOCKS], const ap_int<16> vals[SOC_V3_MAX_COLS]) {
SET_ACT:
    for (uint32_t q = 0; q < 4 * (cols / SOC_ACCEL_BLOCK); q++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 4 max = 96
        soc_beat_t beat;
        for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
            beat(16 * k + 15, 16 * k) = ap_uint<16>(vals[8 * q + k]);
        }
        act_v[0][q % 4][q / 4] = beat;
        if (q % 4 == 0) {
            act_e[0][q / 4] = exps[q / 4];
        }
    }
}

void core_gemv(soc_beat_t * mem, uint32_t w_addr, uint32_t rows, uint32_t cols, bool to_ddr, uint32_t res_addr,
               ap_uint<32> out[SOC_V3_MAX_COLS]) {
    run_rows(mem, rows, cols / SOC_ACCEL_BLOCK, 1, w_addr / BEAT_BYTES, res_addr / BEAT_BYTES,
             SOC_ACCEL_SCALE_BYTES(cols) / BEAT_BYTES, act_v, act_e, true, !to_ddr, out);
}

/* One Q4_0 record of 288 columns (2 scale beats, 9 value beats) to X32: element j = (nibble - 8) x m x
 * 2^(e - 24), rounded once to 2^-19 (soc_eng_embed). */
void core_embed(soc_beat_t * mem, uint32_t row_addr, ap_int<32> x[SOC_V3_DIM]) {
    const uint32_t base = row_addr / BEAT_BYTES, sbeats = SOC_ACCEL_SCALE_BYTES(SOC_V3_DIM) / BEAT_BYTES;
    soc_beat_t     sc[SOC_ACCEL_SCALE_BYTES(SOC_V3_DIM) / BEAT_BYTES];
    for (uint32_t i = 0; i < sbeats; i++) {
        sc[i] = mem[base + i];
    }
EMBED:
    for (uint32_t b = 0; b < SOC_V3_DIM / SOC_ACCEL_BLOCK; b++) {
#pragma HLS PIPELINE II = 1
        const soc_beat_t  vb = mem[base + sbeats + b];
        const ap_uint<16> h  = sc[b / SCALES_PER_BEAT](16 * (b % SCALES_PER_BEAT) + 15, 16 * (b % SCALES_PER_BEAT));
        const wscale_t    ws = decode_scale(h);
        for (int j = 0; j < 32; j++) {
#pragma HLS UNROLL
            const ap_uint<4> nib = j < 16 ? vb(8 * j + 3, 8 * j) : vb(8 * (j - 16) + 7, 8 * (j - 16) + 4);
            const ap_int<5>  q   = ap_int<5>(nib) - 8;
            ap_int<17>       v   = q * ap_int<12>(ws.m); /* |v| <= 8 x 2047 */
            if (ws.neg) {
                v = -v;
            }
            const ap_int<48> t   = ap_int<48>(v) << ws.e;    /* value x 2^24 */
            const ap_int<48> fl  = t >> 5;                   /* to 2^-19, floor */
            const ap_uint<5> rem = ap_uint<5>(t(4, 0));
            const bool       up  = rem > 16 || (rem == 16 && fl[0]);
            x[32 * b + j]        = ap_int<32>(fl + (up ? 1 : 0));
        }
    }
}

uint32_t soc_gemv(soc_beat_t * mem,
                  uint32_t rows, uint32_t cols,
                  uint32_t w_addr, uint32_t act_addr, uint32_t res_addr,
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags, uint32_t vecs,
                  uint32_t * hw_version, uint32_t * hw_caps) {
#pragma HLS INTERFACE mode = m_axi port = mem offset = off bundle = gmem depth = SOC_GEMV_COSIM_BEATS max_read_burst_length = 256 max_write_burst_length = 256 num_read_outstanding = 8 num_write_outstanding = 8
#pragma HLS INTERFACE mode = s_axilite port = rows
#pragma HLS INTERFACE mode = s_axilite port = cols
#pragma HLS INTERFACE mode = s_axilite port = w_addr
#pragma HLS INTERFACE mode = s_axilite port = act_addr
#pragma HLS INTERFACE mode = s_axilite port = res_addr
#pragma HLS INTERFACE mode = s_axilite port = ct_addr
#pragma HLS INTERFACE mode = s_axilite port = ct_len
#pragma HLS INTERFACE mode = s_axilite port = flags
#pragma HLS INTERFACE mode = s_axilite port = vecs
#pragma HLS INTERFACE mode = s_axilite port = hw_version
#pragma HLS INTERFACE mode = s_axilite port = hw_caps
#pragma HLS INTERFACE mode = s_axilite port = return
    (void) ct_addr; /* no XLATE */
    (void) ct_len;
    *hw_version = SOC_V3_VERSION;
    *hw_caps    = SOC_GEMV_CAPS;

    if (flags & SOC_V3_FLAG_TOKEN) { /* the token job: ROWS token, COLS position, W image, ACT KV, RES logits */
        const uint32_t terr = soc_v3_check_token(rows, cols, vecs, w_addr, act_addr, res_addr, flags);
        return terr != SOC_ACCEL_OK ? terr : soc_engine_token(mem, rows, cols, w_addr, act_addr, res_addr);
    }

    const uint32_t err = soc_gemv_check(rows, cols, vecs, w_addr, act_addr, res_addr, flags);
    if (err != SOC_ACCEL_OK || rows == 0) {
        return err;
    }

#pragma HLS ARRAY_PARTITION variable = act_v dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = act_v dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = act_e dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = act_e dim = 2 cyclic factor = 16

    const uint32_t nb     = cols / SOC_ACCEL_BLOCK;
    const uint32_t sbeats = SOC_ACCEL_SCALE_BYTES(cols) / BEAT_BYTES;
    const uint32_t ebeats = SOC_A16_EXP_BYTES(cols) / BEAT_BYTES;
    load_activation(mem, act_addr / BEAT_BYTES, vecs, ebeats, 2u * cols / BEAT_BYTES, act_v, act_e);
    static ap_uint<32> unused[SOC_V3_MAX_COLS];
    run_rows(mem, rows, nb, vecs, w_addr / BEAT_BYTES, res_addr / BEAT_BYTES, sbeats, act_v, act_e, false, false, unused);
    return SOC_ACCEL_OK;
}
