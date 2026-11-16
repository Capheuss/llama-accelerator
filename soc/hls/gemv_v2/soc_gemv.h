/* GEMV accelerator v2 (#75), Vitis HLS top. Spec: soc/docs/INTERFACE.md (interface version 1.0, as v1).
 * v1 is soc/hls/gemv/; v2 is the same core with coalesced result writes (soc_gemv.cpp). */
#ifndef SOC_GEMV_H
#define SOC_GEMV_H

#include <ap_int.h>
#include <stdint.h>

#include "soc_accel_regs.h"

typedef ap_uint<128> soc_beat_t;

/* m_axi depth for co-simulation only (beats): the testbench memory is at least this big. */
#ifndef SOC_GEMV_COSIM_BEATS
#    define SOC_GEMV_COSIM_BEATS 65536
#endif

/* Do not change the argument order or types without changing INTERFACE.md section 2:
 * Vitis HLS derives the register offsets from this signature. */
uint32_t soc_gemv(soc_beat_t * mem,
                  uint32_t rows, uint32_t cols,
                  uint32_t w_addr, uint32_t act_addr, uint32_t res_addr,
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags, uint32_t vecs,
                  uint32_t * hw_version, uint32_t * hw_caps);

/* Results per vector collected on chip before one burst per vector (write_results in soc_gemv.cpp):
 * SOC_GEMV_CR_BEATS beats of 4 FP32 results, so 256 rows. */
#define SOC_GEMV_CR_BEATS 64

/* HW_CAPS of this IP: no XLATE, log2(NACC), max_vecs, max_blocks. Same as v1: v2 changes no interface. */
#define SOC_GEMV_CAPS SOC_ACCEL_MAKE_CAPS(0, SOC_ACCEL_NACC_LOG2, SOC_ACCEL_MAX_VECS, SOC_ACCEL_MAX_BLOCKS)

/* Job checks of INTERFACE.md section 7, in its order 1, 2, 3, 6, 4, 5. Shared by the kernel and the
 * testbench. A probe job (rows = 0) checks only FLAGS, ROWS and the alignment: it touches no memory. */
static inline uint32_t soc_gemv_check(uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w_addr,
                                      uint32_t act_addr, uint32_t res_addr, uint32_t flags) {
    if (flags != 0) {
        return SOC_ACCEL_ERR_FLAGS; /* v1: reserved bits and XLATE alike (HW_CAPS.XLATE = 0) */
    }
    if (rows != 0 && (cols == 0 || cols % SOC_ACCEL_BLOCK != 0 || cols > SOC_ACCEL_MAX_COLS)) {
        return SOC_ACCEL_ERR_COLS;
    }
    if (rows > SOC_ACCEL_MAX_ROWS) {
        return SOC_ACCEL_ERR_ROWS;
    }
    if (rows != 0 && (vecs == 0 || vecs > SOC_ACCEL_MAX_VECS)) {
        return SOC_ACCEL_ERR_VECS;
    }
    if ((w_addr | act_addr | res_addr) % SOC_ACCEL_ALIGN != 0) {
        return SOC_ACCEL_ERR_ALIGN;
    }
    if (rows != 0 && !soc_accel_job_in_range(rows, cols, vecs, w_addr, act_addr, res_addr)) {
        return SOC_ACCEL_ERR_RANGE;
    }
    return SOC_ACCEL_OK;
}

#endif /* SOC_GEMV_H */
