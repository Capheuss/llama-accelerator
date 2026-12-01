/* Whole-model engine golden model (#81 Part B): accel-lm-5M / tiny-lm-8M in fixed point, bit-defined, so
 * the PL engine (soc/hls/gemv_v3/engine/) must match it bit for bit. Plain C, no ggml. Formats and the
 * reasoning for each are in soc/hls/gemv_v3/engine/README.md. This file holds the
 * whole model: the residual format X32, GEMV results into it, RMSNorm into A16, RoPE, the KV cache,
 * attention with its softmax, SwiGLU, the embedding lookup, the logits, and soc_eng_forward (one token). */
#ifndef SOC_ENGINE_H
#define SOC_ENGINE_H

#include <stdint.h>

#include "gemv_exact.h"
#include "soc_accel_v3.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Model shape (accel-lm-5M; tiny-lm-8M has the same widths). */
#define SOC_ENG_DIM     288u
#define SOC_ENG_FFN     768u
#define SOC_ENG_HEADS   6u
#define SOC_ENG_HEAD    48u
#define SOC_ENG_CTX     512u
#define SOC_ENG_VOCAB   4096u
#define SOC_ENG_PAIRS   (SOC_ENG_HEAD / 2u) /* RoPE frequencies per head */

/* X32: the residual stream and every engine-internal vector. int32, value = v x 2^-19 (range +-4096). */
#define SOC_ENG_X32_FRAC 19
/* Norm weights: uint32 holding 24 bits, value = w x 2^-21 (0 .. 8). */
#define SOC_ENG_NW_FRAC 21
/* 1/rms: up to 34 bits, value = r x 2^-24 (eps bounds it by 1/sqrt(eps) ~ 316). */
#define SOC_ENG_INV_FRAC 24
/* RoPE cos/sin: int32 holding 18 bits, value = c x 2^-16 (-1 .. 1 inclusive). */
#define SOC_ENG_ROPE_FRAC 16
#define SOC_ENG_ROPE_BASE 10000.0
/* RMSNorm epsilon: the model's float, 9.999999747e-06, in units of 2^-38 (X32 squared), rounded. */
#define SOC_ENG_EPS_U38 2748779u

__extension__ typedef __int128 soc_eng_i128;

/* round(v x 2^-s), ties to even, for s >= 0. */
soc_eng_i128 soc_eng_rshift_even(soc_eng_i128 v, int s);
int32_t      soc_eng_sat32(soc_eng_i128 v);

/* Conversions at the edges (tests, model load): round to nearest even, saturate. */
int32_t  soc_eng_x32_from_f32(float x);
double   soc_eng_x32_to_double(int32_t v);
uint32_t soc_eng_nw_from_f32(float w);

/* The exact GEMV sum of one row (units 2^-56, gemv_exact.c), and that sum as X32: the engine's GEMV
 * result, rounded once. *nan: the row is out of domain (the standalone job's 0x7fc00000). */
soc_eng_i128 soc_gemv_row_sum_a16(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a, int * nan);
int32_t      soc_eng_x32_from_sum(soc_eng_i128 sum);

/* A16 record from exact values v[i] x 2^unit_log2, the rule of soc_a16_from_f32 (smallest exponent in
 * range at which every value rounds, nearest even, into +-32767; saturation only at the top exponent). */
void soc_a16_from_exact(uint32_t cols, const soc_eng_i128 * v, int unit_log2, uint8_t * record);
/* An A16 record's element as a double (tests). */
double soc_a16_value(uint32_t cols, const uint8_t * record, uint32_t i);

/* RMSNorm: 1/rms as r x 2^-24, then y_i = x_i x r x w_i exactly (units 2^-64), then A16. */
uint64_t soc_eng_rms_inv(uint32_t n, const int32_t * x);
void     soc_eng_rmsnorm_a16(uint32_t n, const int32_t * x, const uint32_t * w, uint8_t * record);

/* RoPE (llama "normal" mode: adjacent pairs) on one head-major vector of SOC_ENG_DIM X32 values, in
 * place, at position pos. The table is built once from double cos/sin of pos x 10000^(-2i/48). */
void soc_eng_rope_table(int32_t table[SOC_ENG_CTX][SOC_ENG_PAIRS][2]);
/* table: the soc_eng_rope_table array, flat ([pos][pair][cos, sin]). */
void soc_eng_rope(const int32_t * table, uint32_t pos, int32_t * x);

/* ---- attention ---- */
/* KV cache: one A16 record of SOC_ENG_DIM values per position, for K (after RoPE) and for V. */
#define SOC_ENG_KV_BYTES SOC_A16_RECORD_BYTES(SOC_ENG_DIM)
/* Softmax probabilities: 24 fraction bits; the 2^-f table has 2^12 entries. */
#define SOC_ENG_P_FRAC   24
#define SOC_ENG_EXP_BITS 12
/* round(2^32 / sqrt(48)) and round(log2(e) x 2^30). */
#define SOC_ENG_QK_SCALE 619925131u
#define SOC_ENG_LOG2E    1549082005u

/* One X32 vector into its KV-cache record (from the exact X32 values), A16 or A8 (soc_eng_kv_bits). */
void soc_eng_kv_record(const int32_t * x, uint8_t * record);
/* #125: the KV records' value width. 16 (default) is v3's A16 records (SOC_ENG_KV_BYTES). At 8 or less the
 * records are A8 (SOC_ENG_KV8_BYTES): the A16 exponent block, then one int8 per value; each 32-value block gets
 * the smallest exponent that keeps its largest value at most 2^(bits-1) - 1 after rounding (nearest even), the
 * values rounded the same way and saturated to +-(2^(bits-1) - 1). 9 .. 15 model narrower values in the A16
 * layout (accuracy studies only). The same width applies to q inside attention and to the attention output
 * (the o projection's input), both kept in the A16 layout: an A8 engine (HW_CAPS KV8) converts all four. */
extern int soc_eng_kv_bits;
#define SOC_ENG_KV8_BYTES (SOC_A16_EXP_BYTES(SOC_ENG_DIM) + SOC_ENG_DIM) /* 304 */
/* Bytes of one KV record at the current soc_eng_kv_bits: SOC_ENG_KV8_BYTES or SOC_ENG_KV_BYTES (the larger,
 * which every KV buffer is sized by). */
size_t soc_eng_kv_record_bytes(void);
void soc_eng_exp2_table(uint32_t table[1u << SOC_ENG_EXP_BITS]);
/* Attention for one token: q (SOC_ENG_DIM X32 values after RoPE) against the n cached positions
 * (records k[0 .. n-1], v[0 .. n-1], the token's own at n - 1), every head. out: SOC_ENG_DIM X32 values,
 * head-major. p (optional): the probabilities, p[h * n + t], value p x 2^-24 before normalising, and
 * sum[h] their sum, for tests. */
void soc_eng_attention(const uint32_t * exp2_table, const int32_t * q, const uint8_t * k, const uint8_t * v, uint32_t n,
                       int32_t * out, uint32_t * p, uint64_t * sum);

/* ---- SwiGLU ---- */
/* sigma(g) as s x 2^-24: SOC_ENG_SIG_N + 1 entries round(2^24 sigma(-16 + i 2^-8)) and linear interpolation
 * between them (one multiply, rounded once), 0 below -16 and the last entry from 16. Chosen over
 * exp2-table + division (2.1e-5 against 2.3e-7 worst error, and a divider per element); the comparison is
 * in soc/hls/gemv_v3/engine/README.md. */
#define SOC_ENG_SIG_FRAC  24
#define SOC_ENG_SIG_STEP  8 /* 2^-8 between entries */
#define SOC_ENG_SIG_RANGE 16
#define SOC_ENG_SIG_N     (2u * SOC_ENG_SIG_RANGE << SOC_ENG_SIG_STEP)
void     soc_eng_sigmoid_table(uint32_t table[SOC_ENG_SIG_N + 1]);
uint32_t soc_eng_sigmoid_lut(const uint32_t * sig_table, int32_t g);
/* silu(gate) x up for n X32 pairs: g x sigma(g) x u exactly (units 2^-62), then A16, one rounding. */
void soc_eng_swiglu_a16(uint32_t n, const int32_t * gate, const int32_t * up, const uint32_t * sig_table, uint8_t * record);

/* ---- the whole model ---- */
#define SOC_ENG_MAX_LAYERS 6u /* accel-lm-5M 3, tiny-lm-8M 6 */

/* Weights as the engine reads them: every matrix as SOC_FMT_* weight records (soc_weight_record_bytes),
 * rows in order; norm weights as SOC_ENG_NW_FRAC fixed point. token_embd uses the same records: a lookup
 * reads one row. */
typedef struct {
    uint32_t        attn_norm[SOC_ENG_DIM], ffn_norm[SOC_ENG_DIM];
    const uint8_t * wq, *wk, *wv, *wo; /* SOC_ENG_DIM x SOC_ENG_DIM */
    const uint8_t * wgate, *wup;       /* SOC_ENG_FFN rows x SOC_ENG_DIM */
    const uint8_t * wdown;             /* SOC_ENG_DIM rows x SOC_ENG_FFN */
} soc_eng_layer;

typedef struct {
    uint32_t        fmt, layers;
    soc_eng_layer   layer[SOC_ENG_MAX_LAYERS];
    uint32_t        out_norm[SOC_ENG_DIM];
    const uint8_t * embd; /* SOC_ENG_VOCAB rows x SOC_ENG_DIM */
    const uint8_t * wout; /* SOC_ENG_VOCAB rows x SOC_ENG_DIM */
} soc_eng_model;

/* The tables the engine holds (built once). */
typedef struct {
    int32_t  rope[SOC_ENG_CTX][SOC_ENG_PAIRS][2];
    uint32_t exp2[1u << SOC_ENG_EXP_BITS];
    uint32_t sig[SOC_ENG_SIG_N + 1];
} soc_eng_tables;
void soc_eng_tables_init(soc_eng_tables * t);

/* KV cache: per layer SOC_ENG_CTX records for K and for V (in DDR on the board). */
typedef struct {
    uint8_t * k[SOC_ENG_MAX_LAYERS];
    uint8_t * v[SOC_ENG_MAX_LAYERS];
} soc_eng_kv;

/* Embedding: element j of a weight record row is q_j x scale (an integer times an FP16 scale), X32 by
 * one rounding (exact unless the scale is below 2^-19). */
void soc_eng_embed(uint32_t fmt, const uint8_t * row_record, int32_t * x);

/* One token at position pos: writes K and V of every layer at pos, and the SOC_ENG_VOCAB logits as X32.
 * trace (optional): the residual after each layer, layers x SOC_ENG_DIM. */
void soc_eng_forward(const soc_eng_model * m, const soc_eng_tables * t, soc_eng_kv * kv, uint32_t token, uint32_t pos,
                     int32_t * logits, int32_t * trace);

/* ---- the model image (INTERFACE.md 11.6) ---- */
/* Bytes of the image for this format, layer count and vocabulary: the header, then embd, out_norm, wout,
 * then per layer attn_norm, ffn_norm, wq, wk, wv, wo, wgate, wup, wdown, in that order. */
size_t soc_eng_image_bytes(uint32_t fmt, uint32_t layers, uint32_t vocab);
/* Writes the image of model m for a design; returns its size, 0 if cap is too small. The HAL builds the
 * same image (from GGUF weights packed as records, and soc_eng_nw_from_f32 norm weights). */
size_t soc_eng_build_image(const soc_eng_model * m, uint32_t design, uint32_t vocab, uint8_t * image, size_t cap);
/* The engine's header checks, as the hardware makes them: SOC_ACCEL_OK and m pointing into the image, or
 * SOC_ACCEL_ERR_MODEL (any field not as in 11.6, an offset unaligned, a block outside image_bytes, or
 * image_bytes above len). *vocab: the model's vocabulary. */
uint32_t soc_eng_parse_image(const uint8_t * image, size_t len, uint32_t design, soc_eng_model * m, uint32_t * vocab);

#ifdef __cplusplus
}
#endif

#endif /* SOC_ENGINE_H */
