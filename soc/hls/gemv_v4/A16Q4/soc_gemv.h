/* GEMV accelerator v4, A16Q4 design (#125; v3, #81, with the v4 engine): Q4_0 weights x A16 activations, exact fixed-point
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
#define SOC_GEMV_HAS_MEMW 1 /* #125: soc_gemv takes memw */

/* AXI reads in flight. The m_axi adapter's read-data buffer holds this many max-length (256-beat) bursts: 66 Kbit at
 * 2. On the board 2, 4 and 8 stream at the same rate (3.75 GB/s on 4,096 x 768) and give the same engine time per
 * token [M, 2026-11-20, #27], while 8 made the buffer the ASIC estimate's largest block (266 Kbit). Override with
 * run_hls.tcl's HLS_CFLAGS=-DSOC_GEMV_RD_OUTSTANDING=<n>. */
#ifndef SOC_GEMV_RD_OUTSTANDING
#    define SOC_GEMV_RD_OUTSTANDING 2
#endif

/* m_axi depth for co-simulation only (beats): the testbench memory is at least this big. */
#ifndef SOC_GEMV_COSIM_BEATS
#    define SOC_GEMV_COSIM_BEATS 65536
#endif

/* Do not change the argument order or types: Vitis HLS derives the register offsets from this
 * signature, and they must stay soc_accel_regs.h's (INTERFACE.md section 2). memw (#125): the same DDR as
 * mem, through the weight reader's own AXI read master (m_axi_gmemw); offset off, so no register. */
uint32_t soc_gemv(soc_beat_t * mem,
                  uint32_t rows, uint32_t cols,
                  uint32_t w_addr, uint32_t act_addr, uint32_t res_addr,
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags, uint32_t vecs,
                  uint32_t * hw_version, uint32_t * hw_caps, soc_beat_t * memw);

/* Results collected on chip before one burst (as v2): 64 beats, 256 rows. */
#define SOC_GEMV_CR_BEATS 64

/* With the whole-model engine (the token job, INTERFACE.md 11.5): HW_CAPS bit 1. */
/* #125: HLS_CFLAGS=-DSOC_GEMV_KV8=1 builds the A8 KV cache, HW_CAPS bit 2. */
#ifndef SOC_GEMV_KV8
#    define SOC_GEMV_KV8 0
#endif
#define SOC_GEMV_CAPS \
    (SOC_V3_MAKE_CAPS(SOC_GEMV_DESIGN, SOC_V3_MAX_VECS, SOC_V3_MAX_BLOCKS) | SOC_V3_CAP_ENGINE | (SOC_GEMV_KV8 ? SOC_V3_CAP_KV8 : 0u))

/* The engine's hooks are soc/hls/gemv_v4/engine/engine_core.h, implemented in soc_gemv.cpp. */

/* Job checks for this design, shared by the kernel, the testbench and soc/tests/accel's stub. */
static inline uint32_t soc_gemv_check(uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w_addr,
                                      uint32_t act_addr, uint32_t res_addr, uint32_t flags) {
    return soc_v3_check(SOC_GEMV_DESIGN, rows, cols, vecs, w_addr, act_addr, res_addr, flags);
}

#endif /* SOC_GEMV_H */
