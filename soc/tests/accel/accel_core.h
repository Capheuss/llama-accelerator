/* The cores accel_test can check (#81): formats, reference, identity, and the record sizes behind the
 * job rules. v2 is soc_accel_regs.h's interface (Q8_0 records on both sides); the v3 designs are
 * soc/golden/soc_accel_v3.h's (provisional until #81 writes INTERFACE.md), named as their directories
 * in soc/hls/gemv_v3/ and their bitstreams llama_accel_v3_<name>. */
#ifndef ACCEL_CORE_H
#define ACCEL_CORE_H

#include <stdint.h>
#include <string.h>

#include "gemv_exact.h"
#include "soc_accel_v3.h"

typedef struct {
    const char * name;
    uint32_t     design; /* SOC_V3_DESIGN_*, 0 for v2 */
    uint32_t     wfmt;   /* SOC_FMT_* */
    uint32_t     act;    /* SOC_ACT_* */
    const char * what;
} accel_core;

static const accel_core ACCEL_CORES[] = {
    { "v2", 0, SOC_FMT_Q8_0, SOC_ACT_Q8_0, "v1/v2: Q8_0 x Q8_0, FP32 hardware order" },
    { "A16Q8", SOC_V3_DESIGN_A16Q8, SOC_FMT_Q8_0, SOC_ACT_A16, "v3 Q8 design with A16 activations: Q8_0 x A16, exact" },
    { "A16Q4", SOC_V3_DESIGN_A16Q4, SOC_FMT_Q4_0, SOC_ACT_A16, "v3 Q4 design: Q4_0 x A16, exact" },
};

static inline const accel_core * accel_core_find(const char * name) {
    for (size_t i = 0; i < sizeof(ACCEL_CORES) / sizeof(ACCEL_CORES[0]); i++) {
        if (!strcmp(ACCEL_CORES[i].name, name)) {
            return &ACCEL_CORES[i];
        }
    }
    return NULL;
}

/* Exact cores are the v3 designs; their reference is soc_gemv_exact_job_act, v2's soc_gemv_hw_job. */
static inline int core_exact(const accel_core * c) {
    return c->design != 0;
}

static inline uint32_t core_version(const accel_core * c) {
    return c->design ? SOC_V3_VERSION : SOC_ACCEL_VERSION;
}

static inline uint32_t core_caps(const accel_core * c) {
    return c->design ? SOC_V3_MAKE_CAPS(c->design, SOC_V3_MAX_VECS, SOC_V3_MAX_BLOCKS)
                     : SOC_ACCEL_MAKE_CAPS(0, SOC_ACCEL_NACC_LOG2, SOC_ACCEL_MAX_VECS, SOC_ACCEL_MAX_BLOCKS);
}

/* Limits: v2's general ones, or v3's purpose-built ones (soc_accel_v3.h). */
static inline uint32_t core_max_cols(const accel_core * c) {
    return c->design ? SOC_V3_MAX_COLS : SOC_ACCEL_MAX_COLS;
}

static inline uint32_t core_max_rows(const accel_core * c) {
    return c->design ? SOC_V3_MAX_ROWS : SOC_ACCEL_MAX_ROWS;
}

static inline uint32_t core_max_vecs(const accel_core * c) {
    return c->design ? SOC_V3_MAX_VECS : SOC_ACCEL_MAX_VECS;
}

static inline uint64_t core_span(const accel_core * c, uint32_t rows, uint32_t cols) {
    return c->design ? soc_v3_span_bytes(c->design, rows, cols) : soc_accel_span_bytes(rows, cols);
}

static inline uint64_t core_act_bytes(const accel_core * c, uint32_t cols, uint32_t vecs) {
    return c->design ? soc_v3_act_bytes(c->design, cols, vecs) : (uint64_t) vecs * SOC_ACCEL_RECORD_BYTES(cols);
}

static inline uint64_t core_timeout_ns(const accel_core * c, uint32_t rows, uint32_t cols, uint32_t vecs) {
    return c->design ? soc_v3_timeout_ns(c->design, rows, cols, vecs) : soc_accel_timeout_ns(rows, cols, vecs);
}

static inline int core_job_fits(const accel_core * c, uint32_t rows, uint32_t cols, uint32_t vecs) {
    return c->design ? soc_v3_job_fits(c->design, rows, cols, vecs) : soc_accel_job_fits(rows, cols, vecs);
}

/* INTERFACE.md section 7's checks with the core's spans (v2: as soc/hls/gemv_v2/soc_gemv.h). */
static inline uint32_t core_check(const accel_core * c, uint32_t rows, uint32_t cols, uint32_t vecs, uint32_t w,
                                  uint32_t act, uint32_t res, uint32_t flags) {
    if (c->design) {
        return soc_v3_check(c->design, rows, cols, vecs, w, act, res, flags);
    }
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
    if (rows != 0 && !soc_accel_job_in_range(rows, cols, vecs, w, act, res)) {
        return SOC_ACCEL_ERR_RANGE;
    }
    return SOC_ACCEL_OK;
}

#endif /* ACCEL_CORE_H */
