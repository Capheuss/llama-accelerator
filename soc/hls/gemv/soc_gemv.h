/* GEMV accelerator v1, Vitis HLS top. Spec: soc/docs/INTERFACE.md (interface version 1.0). */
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
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags,
                  uint32_t * hw_version, uint32_t * hw_caps);

/* Job checks of INTERFACE.md section 7, shared by the kernel and the testbench. */
static inline uint32_t soc_gemv_check(uint32_t rows, uint32_t cols, uint32_t w_addr, uint32_t act_addr,
                                      uint32_t res_addr, uint32_t flags) {
    const uint64_t limit = 1ull << 32;
    if (flags != 0) {
        return SOC_ACCEL_ERR_FLAGS; /* v1: reserved bits and XLATE alike (HW_CAPS.XLATE = 0) */
    }
    if (rows != 0 && (cols == 0 || cols % SOC_ACCEL_BLOCK != 0 || cols > SOC_ACCEL_MAX_COLS)) {
        return SOC_ACCEL_ERR_COLS;
    }
    if (rows > SOC_ACCEL_MAX_ROWS) {
        return SOC_ACCEL_ERR_ROWS;
    }
    if ((w_addr | act_addr | res_addr) % SOC_ACCEL_ALIGN != 0) {
        return SOC_ACCEL_ERR_ALIGN;
    }
    /* A probe job (rows = 0) touches no memory, so it has no range to check. */
    if (rows != 0 && ((uint64_t) w_addr + soc_accel_span_bytes(rows, cols) > limit ||
                      (uint64_t) act_addr + SOC_ACCEL_RECORD_BYTES(cols) > limit ||
                      (uint64_t) res_addr + SOC_ACCEL_RESULT_BYTES((uint64_t) rows) > limit)) {
        return SOC_ACCEL_ERR_RANGE;
    }
    return SOC_ACCEL_OK;
}

#endif /* SOC_GEMV_H */
