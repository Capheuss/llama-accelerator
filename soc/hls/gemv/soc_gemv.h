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
                  uint32_t ct_addr, uint32_t ct_len, uint32_t flags, uint32_t vecs,
                  uint32_t * hw_version, uint32_t * hw_caps);

/* #75 experiments, compile-time; the defaults build v1 exactly.
 *   SOC_GEMV_RES_MODE        0  one result array per vector (INTERFACE.md), one beat per vector every 4 rows
 *                            1  the same layout, written as bursts: SOC_GEMV_CR_BEATS beats (4 rows each) of
 *                               every vector are collected on chip, then each vector's piece is one burst
 *                            2  EXPERIMENTAL, not INTERFACE.md: results interleaved, (row r, vector v) at float
 *                               r * vecs + v from RES_ADDR, one sequential stream; HW_CAPS bit 5 says so
 *   SOC_GEMV_RD_OUTSTANDING  num_read_outstanding of the m_axi port (v1: 8) */
#ifndef SOC_GEMV_RES_MODE
#    define SOC_GEMV_RES_MODE 0
#endif
#ifndef SOC_GEMV_RD_OUTSTANDING
#    define SOC_GEMV_RD_OUTSTANDING 8
#endif
#ifndef SOC_GEMV_CR_BEATS
#    define SOC_GEMV_CR_BEATS 64
#endif
#define SOC_GEMV_CAP_RES_INTERLEAVED (1u << 5) /* experimental, reserved bit of HW_CAPS (#75) */

/* HW_CAPS of this IP: no XLATE, log2(NACC), max_vecs, max_blocks; bit 5 for the interleaved experiment. */
#define SOC_GEMV_CAPS                                                                          \
    (SOC_ACCEL_MAKE_CAPS(0, SOC_ACCEL_NACC_LOG2, SOC_ACCEL_MAX_VECS, SOC_ACCEL_MAX_BLOCKS) | \
     (SOC_GEMV_RES_MODE == 2 ? SOC_GEMV_CAP_RES_INTERLEAVED : 0u))

/* Float index of result (row r, vector v) from RES_ADDR, in this build's layout. */
#define SOC_GEMV_RES_INDEX(rows, vecs, v, r)                                           \
    (SOC_GEMV_RES_MODE == 2 ? (size_t) (r) * (vecs) + (v)                              \
                            : (size_t) (SOC_ACCEL_RESULT_BYTES(rows) / 4u) * (v) + (r))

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
