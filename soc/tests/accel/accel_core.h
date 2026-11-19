/* The cores accel_test can check (#81): formats, reference, and the record sizes behind the job rules.
 * v2 reduces to soc_accel_regs.h's helpers (Q8_0 records on both sides). The v3 cores keep v2's
 * register map and job checks until #81 defines their interface in INTERFACE.md; only the records,
 * and so the spans, differ. */
#ifndef ACCEL_CORE_H
#define ACCEL_CORE_H

#include <stdint.h>
#include <string.h>

#include "gemv_exact.h"

typedef struct {
    const char * name;
    uint32_t     wfmt;  /* SOC_FMT_* */
    uint32_t     act;   /* SOC_ACT_* */
    int          exact; /* reference: soc_gemv_exact_job_act, else soc_gemv_hw_job */
    const char * what;
} accel_core;

static const accel_core ACCEL_CORES[] = {
    { "v2", SOC_FMT_Q8_0, SOC_ACT_Q8_0, 0, "v1/v2: Q8_0 x Q8_0, FP32 hardware order" },
    { "q8", SOC_FMT_Q8_0, SOC_ACT_Q8_0, 1, "v3 Q8 design with its own quantizer: Q8_0 x Q8_0, exact" },
    { "q8a16", SOC_FMT_Q8_0, SOC_ACT_A16, 1, "v3 Q8 design without a quantizer: Q8_0 x A16, exact" },
    { "q4", SOC_FMT_Q4_0, SOC_ACT_A16, 1, "v3 Q4 design: Q4_0 x A16, exact" },
};

static inline const accel_core * accel_core_find(const char * name) {
    for (size_t i = 0; i < sizeof(ACCEL_CORES) / sizeof(ACCEL_CORES[0]); i++) {
        if (!strcmp(ACCEL_CORES[i].name, name)) {
            return &ACCEL_CORES[i];
        }
    }
    return NULL;
}

static inline uint64_t core_span(const accel_core * c, uint32_t rows, uint32_t cols) {
    return (uint64_t) rows * soc_weight_record_bytes(c->wfmt, cols);
}

static inline uint64_t core_act_bytes(const accel_core * c, uint32_t cols, uint32_t vecs) {
    return (uint64_t) vecs * soc_act_record_bytes(c->act, cols);
}

/* soc_accel_timeout_ns with this core's weight span. */
static inline uint64_t core_timeout_ns(const accel_core * c, uint32_t rows, uint32_t cols, uint32_t vecs) {
    return 10000000ull + 10ull * core_span(c, rows, cols) + 2ull * rows * cols * vecs;
}

/* soc_accel_job_fits with this core's records. */
static inline int core_job_fits(const accel_core * c, uint32_t rows, uint32_t cols, uint32_t vecs) {
    return core_act_bytes(c, cols, vecs) + SOC_ACCEL_RESULTS_BYTES(rows, vecs) <= SOC_ACCEL_IO_BYTES &&
           core_timeout_ns(c, rows, cols, vecs) <= SOC_ACCEL_STARTUP_WAIT_NS;
}

/* The job checks of INTERFACE.md section 7, order 1, 2, 3, 6, 4, 5, with this core's spans (as
 * soc/hls/gemv_v2/soc_gemv.h's soc_gemv_check for v2). */
static inline uint32_t core_check(const accel_core * c, uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w,
                                  uint32_t act, uint32_t res, uint32_t flags) {
    if (flags != 0) {
        return SOC_ACCEL_ERR_FLAGS;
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
    if ((w | act | res) % SOC_ACCEL_ALIGN != 0) {
        return SOC_ACCEL_ERR_ALIGN;
    }
    if (rows != 0 && ((uint64_t) w + core_span(c, rows, cols) > SOC_ACCEL_DDR_TOP ||
                      (uint64_t) act + core_act_bytes(c, cols, vecs) > SOC_ACCEL_DDR_TOP ||
                      (uint64_t) res + SOC_ACCEL_RESULTS_BYTES(rows, vecs) > SOC_ACCEL_DDR_TOP)) {
        return SOC_ACCEL_ERR_RANGE;
    }
    return SOC_ACCEL_OK;
}

#endif /* ACCEL_CORE_H */
