/* GEMV accelerator v3, A16Q4 design (#81): Q4_0 weights x A16 activations, exact fixed-point
 * accumulation, one rounding to FP32 per result. Vitis HLS top. The standalone GEMV job keeps v2's
 * signature, so the register map is soc_accel_regs.h's (check_regs.c); records, identity and job checks
 * are INTERFACE.md section 11's (constants in soc/golden/soc_accel_v3.h). Bit exact with
 * soc_gemv_row_exact_a16() in soc/golden/gemv_exact.c. */
#ifndef SOC_GEMV_H
#define SOC_GEMV_H

#include <ap_int.h>
#include <stdint.h>

#include "soc_accel_regs.h"
#include "soc_accel_v3.h"

typedef ap_uint<128> soc_beat_t;

#define SOC_GEMV_DESIGN SOC_V3_DESIGN_A16Q4

/* m_axi depth for co-simulation only (beats): the testbench memory is at least this big. */
#ifndef SOC_GEMV_COSIM_BEATS
#    define SOC_GEMV_COSIM_BEATS 65536
#endif

/* Do not change the argument order or types: Vitis HLS derives the register offsets from this
 * signature, and they must stay soc_accel_regs.h's (INTERFACE.md section 2). */
uint32_t soc_gemv(soc_beat_t * mem,
                  uint32_t rows, uint32_t cols,
                  uint32_t w_addr, uint32_t act_addr, uint32_t res_addr,
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags, uint32_t vecs,
                  uint32_t * hw_version, uint32_t * hw_caps);

/* Results collected on chip before one burst (as v2): 64 beats, 256 rows. */
#define SOC_GEMV_CR_BEATS 64

#define SOC_GEMV_CAPS SOC_V3_MAKE_CAPS(SOC_GEMV_DESIGN, SOC_V3_MAX_VECS, SOC_V3_MAX_BLOCKS)

/* Engine hooks (soc/hls/gemv_v3/engine/): load the engine's A16 vector, run one GEMV with X32 results
 * into out[] or (to_ddr) to DDR at res_addr. Same datapath as the standalone job. */
void a16q4_set_act(uint32_t cols, const ap_int<8> exps[SOC_V3_MAX_BLOCKS], const ap_int<16> vals[SOC_V3_MAX_COLS]);
void a16q4_gemv(soc_beat_t * mem, uint32_t w_addr, uint32_t rows, uint32_t cols, bool to_ddr, uint32_t res_addr,
                ap_uint<32> out[SOC_V3_MAX_COLS]);

/* Job checks for this design, shared by the kernel, the testbench and soc/tests/accel's stub. */
static inline uint32_t soc_gemv_check(uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w_addr,
                                      uint32_t act_addr, uint32_t res_addr, uint32_t flags) {
    return soc_v3_check(SOC_GEMV_DESIGN, rows, cols, vecs, w_addr, act_addr, res_addr, flags);
}

#endif /* SOC_GEMV_H */
