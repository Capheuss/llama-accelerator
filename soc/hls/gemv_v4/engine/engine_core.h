/* What the shared engine (#81 Part B) needs from a design's GEMV core: the only design-specific part.
 * Each design directory implements these next to its datapath, so the engine's GEMVs are the core's own
 * hardware (one instance with the standalone job). INTERFACE.md section 11.
 *
 * #125 (v4): the core no longer reads its weights. The engine's weight reader streams every GEMV's weight
 * records, in job order, from its own AXI read master (memw) into one FIFO (wq), running ahead of the
 * GEMVs; core_gemv takes them from wq. And the core hands each X32 result, as it comes out, to the
 * engine's sink (engine_sink), which does the next step's per-element work there: the q, k, v copies, the
 * residual add with RMSNorm's sum of squares, SwiGLU, and the block maxima of the next A16 or A8
 * conversion. Only A16Q4 implements this interface (A16Q8 keeps v3's and does not build with this engine). */
#ifndef SOC_ENGINE_CORE_H
#define SOC_ENGINE_CORE_H

#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

#include "soc_accel_v3.h"

typedef ap_uint<128> soc_beat_t;

/* #125: 1 builds the A8 KV cache (HW_CAPS KV8, SOC_V3_KV8_RECORD_BYTES): K, V, q in attention and the
 * attention output at 8 bits (soc_eng_kv_bits = 8). 0: v3's A16 records. HLS_CFLAGS=-DSOC_GEMV_KV8=1. */
#ifndef SOC_GEMV_KV8
#    define SOC_GEMV_KV8 0
#endif

/* The weight FIFO between the reader and the GEMVs, in 128-bit beats. #128: 1,024 (16 KB), so the design fits the
 * MRD's 0.5 mm² as an ASIC (0.480 mm² at 28 nm; 4,096 beats, #125's first build, is 0.589). On the board it costs
 * 8.5 us a token against 4,096 (571.6 + 0.393 us x position), about 1% of benchmark.py; 2,048 is no faster there. */
#ifndef SOC_GEMV_WQ_DEPTH
#    define SOC_GEMV_WQ_DEPTH 1024
#endif

/* Where core_gemv's X32 results go when not to DDR (engine_sink). */
enum {
    SOC_SINK_T32,    /* the engine's working vector t32[r] (k, q) */
    SOC_SINK_V,      /* t32[r], and the A16 / A8 block exponents of V */
    SOC_SINK_GATE,   /* g[r] */
    SOC_SINK_SWIGLU, /* g[r] x sigmoid(g[r]) x result exactly, and its A16 block exponents */
    SOC_SINK_RESID   /* x[r] += result (saturating), and the sum of squares of the new x */
};

/* The design (SOC_V3_DESIGN_*) and its weight format (SOC_FMT_*), for the model image's header check. */
uint32_t core_design(void);
uint32_t core_fmt(void);
/* Bytes of one weight record of cols columns in the design's format. */
uint32_t core_record_bytes(uint32_t cols);
/* Load one A16 vector (cols values: an int8 exponent per 32-element block, then the int16 values) into
 * the core's activation buffer. core_load_act: the standalone job's activation record from DDR at
 * act_addr instead. */
void core_load_act(soc_beat_t * mem, uint32_t act_addr, uint32_t cols);
void core_set_act(uint32_t cols, const ap_int<8> exps[SOC_V3_MAX_BLOCKS], const ap_int<16> vals[SOC_V3_MAX_COLS]);
/* One GEMV of rows weight records of cols columns, taken from wq, against the loaded vector: results (X32,
 * the exact sum rounded once; x32 false: FP32, the standalone job's) to DDR at res_addr (to_ddr), or one
 * per row to engine_sink(sink_mode). One instance in hardware. */
void core_gemv(soc_beat_t * mem, hls::stream<soc_beat_t> & wq, uint32_t rows, uint32_t cols, bool to_ddr, uint32_t res_addr,
               uint32_t sink_mode, bool x32);
/* The embedding: the weight record of SOC_V3_DIM columns at row_addr, as X32 (soc_eng_embed). */
void core_embed(soc_beat_t * mem, uint32_t row_addr, ap_int<32> x[SOC_V3_DIM]);

/* The engine's side (engine.cpp). engine_sink: rows X32 results from res_s into the sink's arrays. */
void engine_sink(uint32_t mode, uint32_t rows, hls::stream<ap_uint<32> > & res_s);
/* Testbench access to t32 after a GEMV into SOC_SINK_T32. */
uint32_t engine_t32_at(uint32_t r);

/* Every job after its register checks (engine.cpp), so that every GEMV call sits in one function and HLS
 * builds one datapath. token false: the standalone GEMV job (rows x cols, weights at w, the activation
 * record at act, FP32 results at res). token true: the token job, rows = token, cols = position, w = the
 * model image, act = the KV cache, res = the logits. mem and memw are the same DDR: memw is the weight
 * reader's master. Returns SOC_ACCEL_OK or an AP_RETURN code (INTERFACE.md 11.9). */
uint32_t soc_engine_job(soc_beat_t * mem, soc_beat_t * memw, bool token, uint32_t rows, uint32_t cols, uint32_t w, uint32_t act,
                        uint32_t res);

#endif /* SOC_ENGINE_CORE_H */
