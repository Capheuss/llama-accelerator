/* v3 cores (#81): identity, records and job rules, PROVISIONAL until #81 writes them into INTERFACE.md.
 * Shared by the HLS kernels, their testbenches, soc/tests/accel and (later) the HAL, so they cannot
 * drift apart. Each v3 design is its own core: A16Q4 (Q4_0 x A16, the Q4 design), and A16Q8 or A8Q8 (Q8_0 x A16 or A8)
 * (the Q8 design). The standalone GEMV job keeps v2's register map (soc_accel_regs.h) and its check
 * order (INTERFACE.md section 7); the records, and so the spans, differ, and so do the limits.
 *
 * Purpose-built (#81, decided 2026-11-19): v3 runs only accel-lm-5M and tiny-lm-8M (widths 288 and 768,
 * vocabulary 4,096), so its limits are those models' shapes, not v2's general ones: 768 columns (24
 * blocks), 4,096 rows, and one vector per job. One vector because the graded rate is decode tok/s and the
 * harness sends one request at a time, so every graded GEMV has one vector; prefill only has to fit the
 * time limit (benchmark.py prompts: 45 to 223 tokens, median 116 [M, run96]). Larger jobs return the
 * usual error codes, and the HAL keeps such matrices on the CPU.
 *
 * HW_VERSION 2.0. HW_CAPS: bit 0 XLATE (0), bits 4:1 0 (exact: no accumulator count), bits 7:5 the
 * design, bits 15:8 max_vecs, bits 31:16 max_blocks. v1/v2 (HW_VERSION 1.0) report bits 7:5 as 0. */
#ifndef SOC_ACCEL_V3_H
#define SOC_ACCEL_V3_H

#include <stdint.h>

#include "gemv_exact.h"

#define SOC_V3_VERSION ((2u << 16) | 0u)

#define SOC_V3_MAX_COLS   768u
#define SOC_V3_MAX_BLOCKS (SOC_V3_MAX_COLS / SOC_ACCEL_BLOCK)
#define SOC_V3_MAX_ROWS   4096u
#define SOC_V3_MAX_VECS   1u

#define SOC_V3_DESIGN_A16Q4 1u /* Q4 design: soc/hls/gemv_v3/A16Q4 */
#define SOC_V3_DESIGN_A16Q8 2u /* Q8 design, if its int8 x int16 MACs fit: gemv_v3/A16Q8 */
#define SOC_V3_DESIGN_A8Q8  3u /* Q8 design otherwise: gemv_v3/A8Q8 */

#define SOC_V3_CAP_DESIGN(caps) (((uint32_t) (caps) >> 5) & 7u)
#define SOC_V3_MAKE_CAPS(design, max_vecs, max_blocks) \
    (((uint32_t) (max_blocks) << 16) | (((uint32_t) (max_vecs) & 0xFFu) << 8) | (((uint32_t) (design) & 7u) << 5))

static inline uint32_t soc_v3_weight_fmt(uint32_t design) {
    return design == SOC_V3_DESIGN_A16Q4 ? SOC_FMT_Q4_0 : SOC_FMT_Q8_0;
}

/* SOC_ACT_A8 is not defined until the A8 golden model exists; the A8Q8 design has no records yet. */
static inline uint32_t soc_v3_weight_record_bytes(uint32_t design, uint32_t cols) {
    return design == SOC_V3_DESIGN_A16Q4 ? SOC_Q4_0_RECORD_BYTES(cols) : SOC_ACCEL_RECORD_BYTES(cols);
}

static inline uint32_t soc_v3_act_record_bytes(uint32_t design, uint32_t cols) {
    (void) design;
    return SOC_A16_RECORD_BYTES(cols);
}

static inline uint64_t soc_v3_span_bytes(uint32_t design, uint32_t rows, uint32_t cols) {
    return (uint64_t) rows * soc_v3_weight_record_bytes(design, cols);
}

static inline uint64_t soc_v3_act_bytes(uint32_t design, uint32_t cols, uint32_t vecs) {
    return (uint64_t) vecs * soc_v3_act_record_bytes(design, cols);
}

/* soc_accel_timeout_ns with the design's span. */
static inline uint64_t soc_v3_timeout_ns(uint32_t design, uint32_t rows, uint32_t cols, uint32_t vecs) {
    return 10000000ull + 10ull * soc_v3_span_bytes(design, rows, cols) + 2ull * rows * cols * vecs;
}

/* The HAL's size rule (INTERFACE.md 4.2) with the design's records and limits. */
static inline int soc_v3_job_fits(uint32_t design, uint32_t rows, uint32_t cols, uint32_t vecs) {
    return rows >= 1 && rows <= SOC_V3_MAX_ROWS && cols >= SOC_ACCEL_BLOCK && cols <= SOC_V3_MAX_COLS &&
           cols % SOC_ACCEL_BLOCK == 0 && vecs >= 1 && vecs <= SOC_V3_MAX_VECS &&
           soc_v3_act_bytes(design, cols, vecs) + SOC_ACCEL_RESULTS_BYTES(rows, vecs) <= SOC_ACCEL_IO_BYTES &&
           soc_v3_timeout_ns(design, rows, cols, vecs) <= SOC_ACCEL_STARTUP_WAIT_NS;
}

/* Job checks, INTERFACE.md section 7, order 1, 2, 3, 6, 4, 5. A probe (rows 0) checks only FLAGS, ROWS
 * and the alignment. */
static inline uint32_t soc_v3_check(uint32_t design, uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w_addr,
                                    uint32_t act_addr, uint32_t res_addr, uint32_t flags) {
    if (flags != 0) {
        return SOC_ACCEL_ERR_FLAGS;
    }
    if (rows != 0 && (cols == 0 || cols % SOC_ACCEL_BLOCK != 0 || cols > SOC_V3_MAX_COLS)) {
        return SOC_ACCEL_ERR_COLS;
    }
    if (rows > SOC_V3_MAX_ROWS) {
        return SOC_ACCEL_ERR_ROWS;
    }
    if (rows != 0 && (vecs == 0 || vecs > SOC_V3_MAX_VECS)) {
        return SOC_ACCEL_ERR_VECS;
    }
    if ((w_addr | act_addr | res_addr) % SOC_ACCEL_ALIGN != 0) {
        return SOC_ACCEL_ERR_ALIGN;
    }
    if (rows != 0 && ((uint64_t) w_addr + soc_v3_span_bytes(design, rows, cols) > SOC_ACCEL_DDR_TOP ||
                      (uint64_t) act_addr + soc_v3_act_bytes(design, cols, vecs) > SOC_ACCEL_DDR_TOP ||
                      (uint64_t) res_addr + SOC_ACCEL_RESULTS_BYTES(rows, vecs) > SOC_ACCEL_DDR_TOP)) {
        return SOC_ACCEL_ERR_RANGE;
    }
    return SOC_ACCEL_OK;
}

#endif /* SOC_ACCEL_V3_H */
