/* GEMV accelerator v1: y[r] = sum over blocks of w[r] . a, Q8_0 records, FP32 results.
 * Spec: soc/docs/INTERFACE.md. Bit exact with soc_gemv_row_hw() in soc/golden/gemv_q8_0.c.
 *
 * Structure (one job):
 *   check the job (section 7), write HW_VERSION and HW_CAPS
 *   load the activation record into local memory (scales decoded to FP32)
 *   dataflow over the weight span, one 128-bit beat per cycle:
 *     read_weights   stream the span from mem, split scale beats from value beats
 *     expand_scales  one decoded FP32 weight scale per block
 *     mac            16 int8 products per beat, one block per 2 beats, SOC_ACCEL_NACC accumulators
 *     combine        pairwise tree per row; a separate stage, so it overlaps with the next row
 *     write_results  4 FP32 results per beat to mem
 */
#include "soc_gemv.h"

#include <hls_stream.h>
#include <utils/x_hls_utils.h>

#define NACC        SOC_ACCEL_NACC
#define BEAT_BYTES  16u
#define MAX_VBEATS  (SOC_ACCEL_MAX_COLS / BEAT_BYTES)                       /* value beats per record */
#define MAX_SBEATS  (SOC_ACCEL_SCALE_BYTES(SOC_ACCEL_MAX_COLS) / BEAT_BYTES) /* scale beats per record */
#define SCALES_PER_BEAT 8u
#define SCALE_S_DEPTH   (MAX_SBEATS + 4)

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

static void load_activation(const soc_beat_t * mem, uint32_t abase, uint32_t sbeats, uint32_t vbeats,
                            soc_beat_t act_q[MAX_VBEATS], float act_sc[MAX_SBEATS * SCALES_PER_BEAT]) {
LOAD_ACT:
    for (uint32_t i = 0; i < sbeats + vbeats; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 3 max = 340
        const soc_beat_t beat = mem[abase + i];
        if (i < sbeats) {
            for (uint32_t s = 0; s < SCALES_PER_BEAT; s++) {
#pragma HLS UNROLL
                act_sc[SCALES_PER_BEAT * i + s] = fp16_to_fp32(beat(16 * s + 15, 16 * s));
            }
        } else {
            act_q[i - sbeats] = beat;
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
                const soc_beat_t act_q[MAX_VBEATS], const float act_sc[MAX_SBEATS * SCALES_PER_BEAT],
                hls::stream<float> & lane_s) {
    /* A small RAM, not registers: HLS honours the DEPENDENCE distance on memory, but treats
     * partitioned registers as carried with distance 1, which limits the loop to II = 3. */
    float acc[NACC];
#pragma HLS BIND_STORAGE variable = acc type = ram_2p impl = lutram
#pragma HLS DEPENDENCE variable = acc type = inter dependent = true distance = ACC_DISTANCE
    const uint32_t vbeats = 2 * nb;
    const uint32_t total  = rows * vbeats;
    uint32_t       vb     = 0; /* value beat within the row */
    int32_t        part   = 0; /* first half of the block's dot product */
    float          ws     = 0.0f;
MAC:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 60000
        const soc_beat_t w   = value_s.read();
        const int32_t    d16 = dot16(w, act_q[vb]);
        const uint32_t   b   = vb / 2;
        if ((vb & 1) == 0) {
            part = d16;
            ws   = wsc_s.read();
        } else {
            const float    s     = ws * act_sc[b];
            const float    t     = (float) (part + d16) * s;
            const uint32_t k     = b % NACC;
            const float    old   = b < NACC ? 0.0f : acc[k]; /* each accumulator starts at +0 per row */
            const float    total_k = old + t;
            acc[k]               = total_k;
            if (b + NACC >= nb) {
                /* last update of accumulator k in this row. They leave in the order
                 * k = (first + i) % NACC with first = max(nb - NACC, 0), which combine relies on. */
                lane_s.write(total_k);
            }
        }
        vb = vb + 1 == vbeats ? 0 : vb + 1;
    }
}

/* One lane per cycle, only the `used` lanes a row has: min(nb, NACC) cycles per row, never more
 * than the row's sbeats + 2 * nb beats of weight stream, so this stage keeps up for every shape
 * (at II = NACC per row it fell behind for rows under 8 beats, e.g. 64 columns). */
static void combine(uint32_t rows, uint32_t nb, hls::stream<float> & lane_s, hls::stream<float> & res_s) {
    const uint32_t used  = nb < NACC ? nb : NACC;
    const uint32_t first = nb < NACC ? 0 : (nb - NACC) % NACC;
    const uint32_t total = rows * used;
    float          x[NACC];
#pragma HLS ARRAY_PARTITION variable = x complete
    uint32_t k   = 0; /* lane within the row */
    uint32_t pos = first;
COMBINE:
    for (uint32_t i = 0; i < total; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 40000
        const float v = lane_s.read();
        float       y[NACC];
#pragma HLS ARRAY_PARTITION variable = y complete
        for (uint32_t j = 0; j < NACC; j++) {
#pragma HLS UNROLL
            /* a new row starts from all +0, so lanes a short row does not use stay 0 */
            y[j] = j == pos ? v : (k == 0 ? 0.0f : x[j]);
            x[j] = y[j];
        }
        if (k + 1 == used) {
            /* tree(): adjacent pairs, level by level (INTERFACE.md section 8) */
            for (uint32_t n = NACC; n > 1; n /= 2) {
#pragma HLS UNROLL
                for (uint32_t t = 0; t < n / 2; t++) {
#pragma HLS UNROLL
                    y[t] = y[2 * t] + y[2 * t + 1];
                }
            }
            res_s.write(y[0]);
            k = 0;
        } else {
            k++;
        }
        pos = k == 0 ? first : (pos + 1 == NACC ? 0 : pos + 1);
    }
}

static void write_results(soc_beat_t * mem, uint32_t rbase, uint32_t rows, hls::stream<float> & res_s) {
    const uint32_t beats = (rows + 3) / 4;
WRITE_R:
    for (uint32_t j = 0; j < beats; j++) {
#pragma HLS PIPELINE II = 4
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1250
        soc_beat_t beat = 0;
        for (uint32_t q = 0; q < 4; q++) {
#pragma HLS UNROLL
            if (4 * j + q < rows) {
                beat(32 * q + 31, 32 * q) = float_bits(res_s.read());
            }
        }
        mem[rbase + j] = beat;
    }
}

static void run_rows(soc_beat_t * mem, uint32_t rows, uint32_t nb, uint32_t wbase, uint32_t rbase, uint32_t sbeats,
                     const soc_beat_t act_q[MAX_VBEATS], const float act_sc[MAX_SBEATS * SCALES_PER_BEAT]) {
#pragma HLS DATAFLOW
    hls::stream<soc_beat_t> scale_s("scale_s");
    hls::stream<soc_beat_t> value_s("value_s");
    hls::stream<float>      wsc_s("wsc_s");
    hls::stream<float>      lane_s("lane_s");
    hls::stream<float>      res_s("res_s");
    /* read_weights pushes all of a row's scale beats before its values, while mac may still be on
     * the previous row: scale_s must hold a whole row's scale beats, at any SOC_ACCEL_MAX_COLS. */
#pragma HLS STREAM variable = scale_s depth = SCALE_S_DEPTH
#pragma HLS STREAM variable = value_s depth = 64
#pragma HLS STREAM variable = wsc_s depth = 32
#pragma HLS STREAM variable = lane_s depth = 32
#pragma HLS STREAM variable = res_s depth = 32
    read_weights(mem, wbase, rows, sbeats, 2 * nb, scale_s, value_s);
    expand_scales(rows, nb, scale_s, wsc_s);
    mac(rows, nb, value_s, wsc_s, act_q, act_sc, lane_s);
    combine(rows, nb, lane_s, res_s);
    write_results(mem, rbase, rows, res_s);
}

uint32_t soc_gemv(soc_beat_t * mem,
                  uint32_t rows, uint32_t cols,
                  uint32_t w_addr, uint32_t act_addr, uint32_t res_addr,
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags,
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
#pragma HLS INTERFACE mode = s_axilite port = hw_version
#pragma HLS INTERFACE mode = s_axilite port = hw_caps
#pragma HLS INTERFACE mode = s_axilite port = return
    (void) ct_addr; /* v2 (XLATE) */
    (void) ct_len;
    *hw_version = SOC_ACCEL_VERSION;
    *hw_caps    = SOC_ACCEL_MAKE_CAPS(0, SOC_ACCEL_MAX_BLOCKS);

    const uint32_t err = soc_gemv_check(rows, cols, w_addr, act_addr, res_addr, flags);
    if (err != SOC_ACCEL_OK || rows == 0) {
        return err;
    }

    static soc_beat_t act_q[MAX_VBEATS];
    static float      act_sc[MAX_SBEATS * SCALES_PER_BEAT];
#pragma HLS ARRAY_PARTITION variable = act_sc cyclic factor = 8

    const uint32_t nb     = cols / SOC_ACCEL_BLOCK;
    const uint32_t sbeats = SOC_ACCEL_SCALE_BYTES(cols) / BEAT_BYTES;
    load_activation(mem, act_addr / BEAT_BYTES, sbeats, cols / BEAT_BYTES, act_q, act_sc);
    run_rows(mem, rows, nb, w_addr / BEAT_BYTES, res_addr / BEAT_BYTES, sbeats, act_q, act_sc);
    return SOC_ACCEL_OK;
}
