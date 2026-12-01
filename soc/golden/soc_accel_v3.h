/* v3 cores (#81): identity, records, job rules, and the whole-model engine's token job. INTERFACE.md
 * section 11 (interface version 2.0) is the specification; this header holds its constants.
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
 * HW_VERSION 2.0. HW_CAPS: bit 0 XLATE (0), bit 1 ENGINE, bit 2 KV8 (#125), bits 4:3 0, bits 7:5 the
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
/* HW_CAPS bit 1 in v3 (where v1/v2 hold log2(NACC)): the core has the whole-model engine (token job). */
#define SOC_V3_CAP_ENGINE       (1u << 1)
/* HW_CAPS bit 2 (#125): the engine's KV records are A8 (SOC_V3_KV8_RECORD_BYTES), and q in attention and the
 * attention output are converted at 8 bits too (soc_eng_kv_bits = 8). 0: A16 records (v3). */
#define SOC_V3_CAP_KV8          (1u << 2)
#define SOC_V3_MAKE_CAPS(design, max_vecs, max_blocks) \
    (((uint32_t) (max_blocks) << 16) | (((uint32_t) (max_vecs) & 0xFFu) << 8) | (((uint32_t) (design) & 7u) << 5))

/* ---- the token job (INTERFACE.md 11.5): FLAGS bit 1 ---- */
#define SOC_V3_FLAG_TOKEN   (1u << 1)
#define SOC_ACCEL_ERR_MODEL 7u /* token job: the model image's header does not match this core */

#define SOC_V3_DIM        288u
#define SOC_V3_FFN        768u
#define SOC_V3_HEADS      6u
#define SOC_V3_HEAD       48u
#define SOC_V3_CTX        512u
#define SOC_V3_VOCAB      4096u /* at most; the header gives the model's */
#define SOC_V3_MAX_LAYERS 6u

/* KV cache (11.7): per layer SOC_V3_CTX K records, then SOC_V3_CTX V records, each an A16 record of
 * SOC_V3_DIM values. Sized for SOC_V3_MAX_LAYERS whatever the model. */
#define SOC_V3_KV_RECORD_BYTES SOC_A16_RECORD_BYTES(SOC_V3_DIM)
#define SOC_V3_KV_LAYER_BYTES  (2ull * SOC_V3_CTX * SOC_V3_KV_RECORD_BYTES)
#define SOC_V3_KV_BYTES        ((uint64_t) SOC_V3_MAX_LAYERS * SOC_V3_KV_LAYER_BYTES)
#define SOC_V3_KV_K(kv, l, pos) ((kv) + (uint64_t) (l) * SOC_V3_KV_LAYER_BYTES + (uint64_t) (pos) * SOC_V3_KV_RECORD_BYTES)
#define SOC_V3_KV_V(kv, l, pos) (SOC_V3_KV_K(kv, l, pos) + (uint64_t) SOC_V3_CTX * SOC_V3_KV_RECORD_BYTES)
/* With HW_CAPS KV8 (#125): A8 records (the exponent block, then one int8 per value), packed at their own
 * size from the start of the same K and V regions; the buffer, the layers and the regions stay as above. */
#define SOC_V3_KV8_RECORD_BYTES (SOC_A16_EXP_BYTES(SOC_V3_DIM) + SOC_V3_DIM) /* 304 */
#define SOC_V3_KV_RECORD_BYTES_FOR(caps) (((caps) & SOC_V3_CAP_KV8) ? SOC_V3_KV8_RECORD_BYTES : SOC_V3_KV_RECORD_BYTES)
#define SOC_V3_KV_KR(kv, l, pos, rb) ((kv) + (uint64_t) (l) * SOC_V3_KV_LAYER_BYTES + (uint64_t) (pos) * (rb))
#define SOC_V3_KV_VR(kv, l, pos, rb) (SOC_V3_KV_KR(kv, l, pos, rb) + (uint64_t) SOC_V3_CTX * SOC_V3_KV_RECORD_BYTES)
/* Logits (11.8): SOC_V3_VOCAB int32 X32 values, little-endian two's complement, logit = v x 2^-19 (range
 * -4096 .. 4096 - 2^-19; INT32_MIN / INT32_MAX mean saturated). */
#define SOC_V3_LOGITS_BYTES (4u * SOC_V3_VOCAB)
#define SOC_V3_LOGIT_FRAC   19

/* The reference conversion to llama.cpp's F32 logits: through double, where v x 2^-19 is exact, so the
 * only rounding is the one to float (nearest even). Not (float) v x 2^-19f: (float) v already rounds when
 * |v| > 2^24, i.e. |logit| > 32, which the models reach (34), and that would round twice. */
static inline float soc_v3_logit_to_f32(int32_t v) {
    return (float) ((double) v * (1.0 / (double) (1u << SOC_V3_LOGIT_FRAC)));
}

/* Model image (11.6): this header at the image's base, then every block at its offset (from the base,
 * 16-byte aligned). Matrices are weight records of the design's format, rows in order; norm weights are
 * SOC_V3_DIM uint32 (24 bits used, value w x 2^-21). */
#define SOC_V3_MODEL_MAGIC   "SOCMODL1"
#define SOC_V3_MODEL_VERSION 1u
enum { SOC_V3_ATTN_NORM, SOC_V3_FFN_NORM, SOC_V3_WQ, SOC_V3_WK, SOC_V3_WV, SOC_V3_WO, SOC_V3_WGATE, SOC_V3_WUP, SOC_V3_WDOWN,
       SOC_V3_LAYER_BLOCKS };
typedef struct {
    char     magic[8];
    uint32_t version, design, fmt, layers;
    uint32_t dim, ffn, heads, head, ctx, vocab;
    uint32_t eps_u38;     /* RMSNorm epsilon in units of 2^-38 */
    uint32_t image_bytes; /* the whole image, header included */
    uint32_t embd, out_norm, wout;
    uint32_t layer[SOC_V3_MAX_LAYERS][SOC_V3_LAYER_BLOCKS];
    uint32_t reserved[57]; /* zero; the header is 512 bytes */
} soc_v3_model_header;
typedef char soc_v3_model_header_size[sizeof(soc_v3_model_header) == 512 ? 1 : -1];

/* Token job checks before any memory access (11.9), in v2's order 1, 2, 3, 6, 4, 5: ROWS is the token,
 * COLS the position, W_ADDR the model image, ACT_ADDR the KV cache, RES_ADDR the logits. The header checks
 * (7, then the image's range, 5, then the token against the model's vocabulary, 3) follow its read. */
static inline uint32_t soc_v3_check_token(uint32_t token, uint32_t pos, uint32_t vecs, uint32_t model, uint32_t kv,
                                          uint32_t logits, uint32_t flags) {
    if ((flags & ~SOC_V3_FLAG_TOKEN) != 0) {
        return SOC_ACCEL_ERR_FLAGS;
    }
    if (pos >= SOC_V3_CTX) {
        return SOC_ACCEL_ERR_COLS;
    }
    if (token >= SOC_V3_VOCAB) {
        return SOC_ACCEL_ERR_ROWS;
    }
    if (vecs != 1) {
        return SOC_ACCEL_ERR_VECS;
    }
    if ((model | kv | logits) % SOC_ACCEL_ALIGN != 0) {
        return SOC_ACCEL_ERR_ALIGN;
    }
    if ((uint64_t) model + sizeof(soc_v3_model_header) > SOC_ACCEL_DDR_TOP || (uint64_t) kv + SOC_V3_KV_BYTES > SOC_ACCEL_DDR_TOP ||
        (uint64_t) logits + SOC_V3_LOGITS_BYTES > SOC_ACCEL_DDR_TOP) {
        return SOC_ACCEL_ERR_RANGE;
    }
    return SOC_ACCEL_OK;
}

/* Software's timeout for a token job: 10 ms + 10 ns per byte read (the image, and K and V of every
 * cached position) + 2 ns per MAC of attention. */
static inline uint64_t soc_v3_token_timeout_ns(uint32_t image_bytes, uint32_t layers, uint32_t pos) {
    const uint64_t kv_read = (uint64_t) layers * 2u * (pos + 1u) * SOC_V3_KV_RECORD_BYTES;
    return 10000000ull + 10ull * (image_bytes + kv_read) + 2ull * layers * 2u * (pos + 1u) * SOC_V3_DIM;
}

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
