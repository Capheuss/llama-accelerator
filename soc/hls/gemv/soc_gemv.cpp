/* GEMV accelerator v1: y[r] = sum over blocks of w[r] . a, Q8_0 records, FP32 results.
 * Spec: soc/docs/INTERFACE.md. Bit exact with soc_gemv_row_hw() in soc/golden/gemv_q8_0.c.
 *
 * Structure (one job of `vecs` activation vectors, 1 .. SOC_ACCEL_MAX_VECS):
 *   check the job (section 7), write HW_VERSION and HW_CAPS
 *   load the vecs activation records into local memory (scales decoded to FP32)
 *   dataflow over the weight span, one 128-bit beat per cycle; the weights are read once for all vectors:
 *     read_weights   stream the span from mem, split scale beats from value beats
 *     expand_scales  one decoded FP32 weight scale per block
 *     mac            per beat, 16 int8 products for every vector in parallel; one block per 2 beats,
 *                    SOC_ACCEL_NACC accumulators per vector
 *     combine        pairwise tree per row and vector, one vector per cycle; a separate stage, so it
 *                    overlaps with the next row
 *     write_results  4 FP32 results of one vector per beat, into that vector's result array
 */
#include "soc_gemv.h"

#include <hls_stream.h>
#include <utils/x_hls_utils.h>

#define NACC        SOC_ACCEL_NACC
#define NVEC        SOC_ACCEL_MAX_VECS
#define BEAT_BYTES  16u
#define MAX_VBEATS  (SOC_ACCEL_MAX_COLS / BEAT_BYTES)                       /* value beats per record */
#define MAX_SBEATS  (SOC_ACCEL_SCALE_BYTES(SOC_ACCEL_MAX_COLS) / BEAT_BYTES) /* scale beats per record */
#define SCALES_PER_BEAT 8u
#define SCALE_S_DEPTH   (MAX_SBEATS + 4)
/* Mode 1 flushes for up to vecs x SOC_GEMV_CR_BEATS cycles; the results arriving meanwhile wait here. */
#define SOC_GEMV_RES_S_DEPTH (SOC_GEMV_RES_MODE == 1 ? NVEC * SOC_GEMV_CR_BEATS : 64)

/* One value per vector, moved between stages as one stream element. */
struct vec_f {
    float x[NVEC];
};

/* Distance, in mac loop iterations, between two updates of the same accumulator: NACC blocks of
 * 2 beats. Tells HLS the real dependence so the FP add can pipeline (INTERFACE.md section 8). */
static const int ACC_DISTANCE = 2 * NACC;

static ap_uint<32> float_bits(float f) {
    fp_struct<float> s(f);
    return s.data();
}

/* FP16 bits to FP32, exact. Subnormals by bit inspection, never through a half-to-float core
 * (it may flush them). Same steps as soc_fp16_to_fp32() in the golden model. */
static float fp16_to_fp32(ap_uint<16> h) {
    const ap_uint<1>  sign = h[15];
    const ap_uint<5>  exp  = h(14, 10);
    const ap_uint<10> man  = h(9, 0);
    fp_struct<float> f;
    if (exp == 0) {
        /* man x 2^-24 built directly: with the leading one at bit p, the value is
         * 1.m x 2^(p - 24), so exponent field p + 103 and the bits below p as the fraction.
         * Exact, like the golden (float) man * 2^-24, with no int-to-float or multiplier.
         * Zero is +0 for either sign, as in the golden model. */
        if (man == 0) {
            return 0.0f;
        }
        int p = 0;
        for (int i = 0; i < 10; i++) {
#pragma HLS UNROLL
            if (man[i]) {
                p = i;
            }
        }
        ap_uint<24> m = man;
        m <<= 23 - p;
        f.sign = sign;
        f.exp  = ap_uint<8>(p + 103);
        f.sig  = m(22, 0);
        return f.to_ieee();
    }
    f.sign = sign;
    f.exp  = exp == 31 ? ap_uint<8>(255) : ap_uint<8>(exp + 112);
    f.sig  = ap_uint<23>(man) << 13;
    return f.to_ieee();
}

/* Sum of the 16 int8 products in one beat pair. Exact in 32 bits. */
static int32_t dot16(soc_beat_t w, soc_beat_t a) {
#pragma HLS INLINE
    int32_t s = 0;
    for (int j = 0; j < 16; j++) {
#pragma HLS UNROLL
        const ap_int<8> x = w(8 * j + 7, 8 * j);
        const ap_int<8> y = a(8 * j + 7, 8 * j);
        s += (int32_t) (x * y);
    }
    return s;
}

/* The vecs activation records, back to back at stride rbeats (INTERFACE.md section 3.3). */
static void load_activation(const soc_beat_t * mem, uint32_t abase, uint32_t vecs, uint32_t sbeats, uint32_t vbeats,
                            soc_beat_t act_q[NVEC][MAX_VBEATS], float act_sc[NVEC][MAX_SBEATS * SCALES_PER_BEAT]) {
    const uint32_t rbeats = sbeats + vbeats;
    const uint32_t total  = vecs * rbeats;
    uint32_t       v = 0, pos = 0;
LOAD_ACT:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 3 max = 2720
        const soc_beat_t beat = mem[abase + i];
        if (pos < sbeats) {
            for (uint32_t s = 0; s < SCALES_PER_BEAT; s++) {
#pragma HLS UNROLL
                act_sc[v][SCALES_PER_BEAT * pos + s] = fp16_to_fp32(beat(16 * s + 15, 16 * s));
            }
        } else {
            act_q[v][pos - sbeats] = beat;
        }
        if (pos + 1 == rbeats) {
            pos = 0;
            v++;
        } else {
            pos++;
        }
    }
}

static void read_weights(const soc_beat_t * mem, uint32_t wbase, uint32_t rows, uint32_t sbeats, uint32_t vbeats,
                         hls::stream<soc_beat_t> & scale_s, hls::stream<soc_beat_t> & value_s) {
    const uint32_t rbeats = sbeats + vbeats;
    const uint32_t total  = rows * rbeats; /* < 2^28: the range check bounds the span to 4 GB */
    uint32_t       pos    = 0;
READ_W:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 3 max = 60000
        const soc_beat_t beat = mem[wbase + i];
        if (pos < sbeats) {
            scale_s.write(beat);
        } else {
            value_s.write(beat);
        }
        pos = pos + 1 == rbeats ? 0 : pos + 1;
    }
}

static void expand_scales(uint32_t rows, uint32_t nb, hls::stream<soc_beat_t> & scale_s, hls::stream<float> & wsc_s) {
    const uint32_t total = rows * nb;
    uint32_t       b     = 0;
    soc_beat_t     beat  = 0;
EXPAND:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 30000
        const uint32_t s = b % SCALES_PER_BEAT;
        if (s == 0) {
            beat = scale_s.read();
        }
        wsc_s.write(fp16_to_fp32(beat(16 * s + 15, 16 * s)));
        b = b + 1 == nb ? 0 : b + 1;
    }
}

static void mac(uint32_t rows, uint32_t nb, hls::stream<soc_beat_t> & value_s, hls::stream<float> & wsc_s,
                const soc_beat_t act_q[NVEC][MAX_VBEATS], const float act_sc[NVEC][MAX_SBEATS * SCALES_PER_BEAT],
                hls::stream<vec_f> & lane_s) {
    /* Small RAMs, not registers: HLS honours the DEPENDENCE distance on memory, but treats
     * partitioned registers as carried with distance 1, which limits the loop to II = 3.
     * One RAM per vector; every vector runs in every cycle, used or not (unused lanes are dropped later). */
    float acc[NVEC][NACC];
#pragma HLS ARRAY_PARTITION variable = acc dim = 1 complete
#pragma HLS BIND_STORAGE variable = acc type = ram_2p impl = lutram
#pragma HLS DEPENDENCE variable = acc type = inter dependent = true distance = ACC_DISTANCE
    const uint32_t vbeats = 2 * nb;
    const uint32_t total  = rows * vbeats;
    uint32_t       vb     = 0; /* value beat within the row */
    int32_t        part[NVEC]; /* first half of the block's dot product, per vector */
#pragma HLS ARRAY_PARTITION variable = part complete
    float          ws     = 0.0f;
MAC:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 60000
        const soc_beat_t w = value_s.read();
        const uint32_t   b = vb / 2;
        const uint32_t   k = b % NACC;
        if ((vb & 1) == 0) {
            ws = wsc_s.read();
        }
        vec_f lanes;
        for (uint32_t v = 0; v < NVEC; v++) {
#pragma HLS UNROLL
            const int32_t d16 = dot16(w, act_q[v][vb]);
            if ((vb & 1) == 0) {
                part[v] = d16;
            } else {
                const float s       = ws * act_sc[v][b];
                const float t       = (float) (part[v] + d16) * s;
                const float old     = b < NACC ? 0.0f : acc[v][k]; /* each accumulator starts at +0 per row */
                const float total_k = old + t;
                acc[v][k]           = total_k;
                lanes.x[v]          = total_k;
            }
        }
        if ((vb & 1) != 0 && b + NACC >= nb) {
            /* last update of accumulator k in this row, for every vector at once. They leave in the
             * order k = (first + i) % NACC with first = max(nb - NACC, 0), which combine relies on. */
            lane_s.write(lanes);
        }
        vb = vb + 1 == vbeats ? 0 : vb + 1;
    }
}

/* Per row: `used` = min(nb, NACC) lane reads (each one accumulator of every vector), then `vecs` trees,
 * one vector per cycle, each in the order of INTERFACE.md section 8. used + vecs cycles per row (at most 16),
 * within the row's sbeats + 2 * nb beats of weight stream from 256 columns up; smaller rows are not
 * throughput critical and only stall the stream briefly. Results leave row by row, vector 0 first. */
static void combine(uint32_t rows, uint32_t nb, uint32_t vecs, hls::stream<vec_f> & lane_s, hls::stream<float> & res_s) {
    const uint32_t used  = nb < NACC ? nb : NACC;
    const uint32_t first = nb < NACC ? 0 : (nb - NACC) % NACC;
    const uint32_t steps = used + vecs;
    const uint32_t total = rows * steps;
    float          x[NVEC][NACC];
#pragma HLS ARRAY_PARTITION variable = x complete dim = 0
    uint32_t k   = 0; /* step within the row */
    uint32_t pos = first;
COMBINE:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 40000
        if (k < used) {
            const vec_f l = lane_s.read();
            for (uint32_t v = 0; v < NVEC; v++) {
#pragma HLS UNROLL
                for (uint32_t j = 0; j < NACC; j++) {
#pragma HLS UNROLL
                    /* a new row starts from all +0, so lanes a short row does not use stay 0 */
                    x[v][j] = j == pos ? l.x[v] : (k == 0 ? 0.0f : x[v][j]);
                }
            }
            pos = pos + 1 == NACC ? 0 : pos + 1;
        } else {
            const uint32_t v = k - used;
            float          y[NACC];
#pragma HLS ARRAY_PARTITION variable = y complete
            for (uint32_t j = 0; j < NACC; j++) {
#pragma HLS UNROLL
                y[j] = x[v][j];
            }
            /* tree(): adjacent pairs, level by level (INTERFACE.md section 8) */
            for (uint32_t n = NACC; n > 1; n /= 2) {
#pragma HLS UNROLL
                for (uint32_t t = 0; t < n / 2; t++) {
#pragma HLS UNROLL
                    y[t] = y[2 * t] + y[2 * t + 1];
                }
            }
            res_s.write(y[0]);
        }
        if (k + 1 == steps) {
            k   = 0;
            pos = first;
        } else {
            k++;
        }
    }
}

/* Results arrive row by row, vecs per row. Array v is at rbase + v * rsb beats (INTERFACE.md section 3.4).
 * Four rows of every vector are gathered, then written as one beat per vector: vecs reads per row, plus
 * vecs writes per 4 rows. Bytes past 4 * rows in the last beat of an array are written as 0. */
#if SOC_GEMV_RES_MODE == 0
static void write_results(soc_beat_t * mem, uint32_t rbase, uint32_t rows, uint32_t vecs, hls::stream<float> & res_s) {
    const uint32_t rsb   = (rows + 3) / 4;
    const uint32_t total = rows * vecs + rsb * vecs;
    float          buf[NVEC][4];
#pragma HLS ARRAY_PARTITION variable = buf complete dim = 0
    bool     writing = false;
    uint32_t r = 0, q = 0, v = 0, n = 0, j = 0, wv = 0;
WRITE_R:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 12000
        if (!writing) {
            buf[v][q] = res_s.read();
            if (v + 1 == vecs) {
                v = 0;
                if (q == 3 || r + 1 == rows) {
                    writing = true;
                    n       = q + 1;
                    wv      = 0;
                    q       = 0;
                } else {
                    q++;
                }
                r++;
            } else {
                v++;
            }
        } else {
            soc_beat_t beat = 0;
            for (uint32_t t = 0; t < 4; t++) {
#pragma HLS UNROLL
                beat(32 * t + 31, 32 * t) = t < n ? float_bits(buf[wv][t]) : ap_uint<32>(0);
            }
            mem[rbase + wv * rsb + j] = beat;
            if (wv + 1 == vecs) {
                writing = false;
                j++;
            } else {
                wv++;
            }
        }
    }
}

#elif SOC_GEMV_RES_MODE == 1
/* Same layout as mode 0, written in bursts (#75). With vecs > 1, mode 0 writes one beat into each
 * vector's array every 4 rows: consecutive beats megabytes apart, each its own single-beat write.
 * Here the results of up to SOC_GEMV_CR_BEATS beats (4 rows each) of every vector are collected on
 * chip, then each vector's piece is written as one burst. res_s is deep enough to keep the upstream
 * stages running during a flush (vecs x SOC_GEMV_CR_BEATS cycles). */
static void write_results(soc_beat_t * mem, uint32_t rbase, uint32_t rows, uint32_t vecs, hls::stream<float> & res_s) {
    const uint32_t    rsb = (rows + 3) / 4;
    static soc_beat_t cbuf[NVEC][SOC_GEMV_CR_BEATS];
#pragma HLS ARRAY_PARTITION variable = cbuf complete dim = 1
    float stage[NVEC][4];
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
            const float f = res_s.read();
            stage[v][q]   = f;
            if (v + 1 == vecs) {
                v = 0;
                if (q == 3 || r0 + 4 * b + q + 1 == rows) {
                    for (uint32_t u = 0; u < NVEC; u++) {
#pragma HLS UNROLL
                        soc_beat_t beat = 0;
                        for (uint32_t t = 0; t < 4; t++) {
#pragma HLS UNROLL
                            const float x = u == vecs - 1 && t == q ? f : stage[u][t];
                            beat(32 * t + 31, 32 * t) = t <= q ? float_bits(x) : ap_uint<32>(0);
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
#elif SOC_GEMV_RES_MODE == 2
/* EXPERIMENTAL layout (#75, not INTERFACE.md): (row r, vector v) at float r * vecs + v. res_s already
 * delivers results in that order, so the writer packs 4 per beat into one sequential burst stream. */
static void write_results(soc_beat_t * mem, uint32_t rbase, uint32_t rows, uint32_t vecs, hls::stream<float> & res_s) {
    const uint32_t total = rows * vecs;
    const uint32_t nbeat = (total + 3) / 4;
WRITE_I:
    for (uint32_t k = 0; k < nbeat; k++) {
#pragma HLS PIPELINE II = 4
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 12000
        soc_beat_t beat = 0;
        for (uint32_t t = 0; t < 4; t++) {
#pragma HLS UNROLL
            if (4 * k + t < total) {
                beat(32 * t + 31, 32 * t) = float_bits(res_s.read());
            }
        }
        mem[rbase + k] = beat;
    }
}
#else
#    error "SOC_GEMV_RES_MODE must be 0, 1 or 2"
#endif

static void run_rows(soc_beat_t * mem, uint32_t rows, uint32_t nb, uint32_t vecs, uint32_t wbase, uint32_t rbase,
                     uint32_t sbeats, const soc_beat_t act_q[NVEC][MAX_VBEATS],
                     const float act_sc[NVEC][MAX_SBEATS * SCALES_PER_BEAT]) {
#pragma HLS DATAFLOW
    hls::stream<soc_beat_t> scale_s("scale_s");
    hls::stream<soc_beat_t> value_s("value_s");
    hls::stream<float>      wsc_s("wsc_s");
    hls::stream<vec_f>      lane_s("lane_s");
    hls::stream<float>      res_s("res_s");
    /* read_weights pushes all of a row's scale beats before its values, while mac may still be on
     * the previous row: scale_s must hold a whole row's scale beats, at any SOC_ACCEL_MAX_COLS. */
#pragma HLS STREAM variable = scale_s depth = SCALE_S_DEPTH
#pragma HLS STREAM variable = value_s depth = 64
#pragma HLS STREAM variable = wsc_s depth = 32
#pragma HLS STREAM variable = lane_s depth = 32
#pragma HLS STREAM variable = res_s depth = SOC_GEMV_RES_S_DEPTH
    read_weights(mem, wbase, rows, sbeats, 2 * nb, scale_s, value_s);
    expand_scales(rows, nb, scale_s, wsc_s);
    mac(rows, nb, value_s, wsc_s, act_q, act_sc, lane_s);
    combine(rows, nb, vecs, lane_s, res_s);
    write_results(mem, rbase, rows, vecs, res_s);
}

uint32_t soc_gemv(soc_beat_t * mem,
                  uint32_t rows, uint32_t cols,
                  uint32_t w_addr, uint32_t act_addr, uint32_t res_addr,
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags, uint32_t vecs,
                  uint32_t * hw_version, uint32_t * hw_caps) {
#pragma HLS INTERFACE mode = m_axi port = mem offset = off bundle = gmem depth = SOC_GEMV_COSIM_BEATS max_read_burst_length = 256 max_write_burst_length = 256 num_read_outstanding = SOC_GEMV_RD_OUTSTANDING num_write_outstanding = 8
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
    (void) ct_addr; /* v2 (XLATE) */
    (void) ct_len;
    *hw_version = SOC_ACCEL_VERSION;
    *hw_caps    = SOC_GEMV_CAPS;

    const uint32_t err = soc_gemv_check(rows, cols, vecs, w_addr, act_addr, res_addr, flags);
    if (err != SOC_ACCEL_OK || rows == 0) {
        return err;
    }

    static soc_beat_t act_q[NVEC][MAX_VBEATS];
    static float      act_sc[NVEC][MAX_SBEATS * SCALES_PER_BEAT];
#pragma HLS ARRAY_PARTITION variable = act_q dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = act_sc dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = act_sc dim = 2 cyclic factor = 8

    const uint32_t nb     = cols / SOC_ACCEL_BLOCK;
    const uint32_t sbeats = SOC_ACCEL_SCALE_BYTES(cols) / BEAT_BYTES;
    load_activation(mem, act_addr / BEAT_BYTES, vecs, sbeats, cols / BEAT_BYTES, act_q, act_sc);
    run_rows(mem, rows, nb, vecs, w_addr / BEAT_BYTES, res_addr / BEAT_BYTES, sbeats, act_q, act_sc);
    return SOC_ACCEL_OK;
}
