/* What the shared engine (#81 Part B) needs from a design's GEMV core: the only design-specific part.
 * Each design directory (A16Q4, A16Q8, A8Q8) implements these next to its datapath, so the engine's GEMVs
 * are the core's own hardware (one instance with the standalone job). INTERFACE.md section 11. */
#ifndef SOC_ENGINE_CORE_H
#define SOC_ENGINE_CORE_H

#include <ap_int.h>
#include <stdint.h>

#include "soc_accel_v3.h"

typedef ap_uint<128> soc_beat_t;

/* The design (SOC_V3_DESIGN_*) and its weight format (SOC_FMT_*), for the model image's header check. */
uint32_t core_design(void);
uint32_t core_fmt(void);
/* Bytes of one weight record of cols columns in the design's format. */
uint32_t core_record_bytes(uint32_t cols);
/* Load one A16 vector (cols values: an int8 exponent per 32-element block, then the int16 values) into
 * the core's activation buffer. A8Q8 converts here. core_load_act: the standalone job's activation record
 * from DDR at act_addr instead. */
void core_load_act(soc_beat_t * mem, uint32_t act_addr, uint32_t cols);
void core_set_act(uint32_t cols, const ap_int<8> exps[SOC_V3_MAX_BLOCKS], const ap_int<16> vals[SOC_V3_MAX_COLS]);
/* One GEMV of rows weight records of cols columns at byte address w_addr against the loaded vector: X32
 * results (the exact sum rounded once; x32 false: FP32, the standalone job's) into out[0 .. rows-1], or
 * (to_ddr) to DDR at res_addr. One instance in hardware: every call is in soc_engine_job. */
void core_gemv(soc_beat_t * mem, uint32_t w_addr, uint32_t rows, uint32_t cols, bool to_ddr, uint32_t res_addr,
               ap_uint<32> out[SOC_V3_MAX_COLS], bool x32);
/* The embedding: the weight record of SOC_V3_DIM columns at row_addr, as X32 (soc_eng_embed). */
void core_embed(soc_beat_t * mem, uint32_t row_addr, ap_int<32> x[SOC_V3_DIM]);

/* Every job after its register checks (engine.cpp), so that every GEMV call sits in one function and HLS
 * builds one datapath. token false: the standalone GEMV job (rows x cols, weights at w, the activation
 * record at act, FP32 results at res). token true: the token job, rows = token, cols = position, w = the
 * model image, act = the KV cache, res = the logits. Returns SOC_ACCEL_OK or an AP_RETURN code
 * (INTERFACE.md 11.9). */
uint32_t soc_engine_job(soc_beat_t * mem, bool token, uint32_t rows, uint32_t cols, uint32_t w, uint32_t act, uint32_t res);

#endif /* SOC_ENGINE_CORE_H */
