/* Exact fixed-point GEMV golden model for v3 (#104, #81 option B). Plain C, no ggml.
 *
 * Every block term dot_b x dw_b x da_b is an exact integer multiple of 2^-48 (every finite FP16 is a
 * multiple of 2^-24). The terms are added exactly in a 128-bit integer and the sum is rounded once to
 * FP32, round to nearest even. So the result is the correctly rounded value of the exact dot product,
 * whatever the summation order: hardware with any number of accumulators, pipelined or not, must give
 * these bits. Lab 2 part 5's quants_hls_fixed (ap_fixed<107,59>) does the same for Q8_0.
 *
 * Formats: Q8_0 or Q4_0 weights (Q4_0 records use the layout below), against either a Q8_0 activation
 * record (INTERFACE.md 3.1) or an A16 activation record (fixed point, no quantizer, #81; below).
 *
 * Inf and NaN scales (FP16 exponent 31) are outside the domain: ggml's quantizers never produce them
 * from finite input. A row with one, in the weight or the activation, gives the quiet NaN 0x7fc00000.
 */
#ifndef SOC_GEMV_EXACT_H
#define SOC_GEMV_EXACT_H

#include <stddef.h>
#include <stdint.h>

#include "soc_accel_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ggml type ids, used as the format field of vector files. */
#define SOC_FMT_Q4_0 2u
#define SOC_FMT_Q8_0 8u

/* Same layout as ggml block_q4_0: FP16 scale bits, then 16 bytes. Byte j holds element j in its low
 * nibble and element j + 16 in its high nibble; the value is nibble - 8. */
typedef struct {
    uint16_t d;
    uint8_t  qs[SOC_ACCEL_BLOCK / 2];
} soc_q4_0_block;

/* Q4_0 weight record, PROVISIONAL until #81 fixes it in INTERFACE.md: like the Q8_0 record (3.1), the
 * nb FP16 scales first, zero-padded to a multiple of 16 bytes, then each block's 16 bytes in ggml's
 * nibble order. Changing it means changing these three items and regenerating the vectors. */
#define SOC_Q4_0_VALUE_BYTES(cols)  ((cols) / 2u)
#define SOC_Q4_0_RECORD_BYTES(cols) (SOC_ACCEL_SCALE_BYTES(cols) + SOC_Q4_0_VALUE_BYTES(cols))
void soc_q4_0_pack_row(uint32_t cols, const soc_q4_0_block * blocks, uint8_t * record);
void soc_q4_0_unpack_row(uint32_t cols, const uint8_t * record, soc_q4_0_block * blocks);

/* A16 activation record, PROVISIONAL until #81 fixes it in INTERFACE.md: the activation path without a
 * quantizer (the Q4 design, and the Q8 design if it skips one). Per 32-element block b one int8 exponent
 * e_b, the nb exponents zero-padded to a multiple of 16 bytes, then cols int16 values, little-endian.
 * Element j of block b is v_j x 2^e_b. e_b must be in SOC_A16_EXP_MIN .. SOC_A16_EXP_MAX; any other
 * exponent byte (soc_a16_from_f32 writes SOC_A16_EXP_NAN for a NaN or Inf input) makes the row's
 * result the quiet NaN. One exponent for every block is allowed: the format does not require a
 * per-block choice. The range covers magnitudes up to 32767 x 2^8 (Q8_0's largest is 127 x 65504 ~ 2^23)
 * and keeps the exact sum below 2^116 (gemv_exact.c). */
#define SOC_A16_EXP_MIN  (-32)
#define SOC_A16_EXP_MAX  8
#define SOC_A16_EXP_NAN  0x7f
#define SOC_A16_VAL_MAX  32767
#define SOC_A16_EXP_BYTES(cols)    SOC_ACCEL_ROUND_UP((cols) / SOC_ACCEL_BLOCK, SOC_ACCEL_ALIGN)
#define SOC_A16_RECORD_BYTES(cols) (SOC_A16_EXP_BYTES(cols) + 2u * (cols))

/* Activation formats: the act_fmt field of vector files. */
#define SOC_ACT_Q8_0 0u
#define SOC_ACT_A16  1u

/* Activation record size for an activation format (SOC_ACT_*), 0 for an unknown one. */
size_t soc_act_record_bytes(uint32_t act, uint32_t cols);

/* F32 to an A16 record, the reference conversion (the HAL for standalone GEMV jobs, and the definition
 * the engine's norm output must match where it produces A16 from a wider value). Per block: the smallest
 * exponent in range for which every value rounds (to nearest, ties to even) into -32767 .. 32767; values
 * still too large at SOC_A16_EXP_MAX saturate. An all-zero block gets SOC_A16_EXP_MIN. A block with a
 * NaN or Inf gets SOC_A16_EXP_NAN and zero values. */
void soc_a16_from_f32(uint32_t cols, const float * x, uint8_t * record);

/* Weight record size for a format (SOC_FMT_*), 0 for an unknown format. */
size_t soc_weight_record_bytes(uint32_t fmt, uint32_t cols);

/* One row: w is a weight record of format fmt, a a Q8_0 activation record. */
float soc_gemv_row_exact(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a);

/* One row: w a weight record of format fmt, a an A16 activation record. Exact, rounded once to FP32. */
float soc_gemv_row_exact_a16(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a);

/* Either activation format (SOC_ACT_*): soc_gemv_row_exact or soc_gemv_row_exact_a16. */
float soc_gemv_row_exact_act(uint32_t fmt, uint32_t act, uint32_t cols, const uint8_t * w, const uint8_t * a);

/* One job, layout as soc_gemv_hw_job (gemv_q8_0.h): rows weight records of format fmt, vecs activation
 * records, result array v at res + v * SOC_GEMV_RES_STRIDE(rows). Writes only res[v][0 .. rows-1]. */
void soc_gemv_exact_job(uint32_t fmt, uint32_t rows, uint32_t cols, uint32_t vecs, const uint8_t * w,
                        const uint8_t * a, float * res);
/* The same for activation records of format act (SOC_ACT_*), each soc_act_record_bytes(act, cols). */
void soc_gemv_exact_job_act(uint32_t fmt, uint32_t act, uint32_t rows, uint32_t cols, uint32_t vecs,
                            const uint8_t * w, const uint8_t * a, float * res);

/* S of INTERFACE.md section 8 for either format: sum over elements of |w_j * a_j| * |dw_b * da_b|. Use with
 * soc_gemv_close() / soc_gemv_tol() to compare a CPU order (ggml) with the exact result. */
double soc_gemv_row_abs_sum_fmt(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a);
/* S for either activation format; and the row in double precision (a float order for the A16 path, which
 * no ggml kernel computes; exact for dot products of up to 53 significant bits, within soc_gemv_tol). */
double soc_gemv_row_abs_sum_act(uint32_t fmt, uint32_t act, uint32_t cols, const uint8_t * w, const uint8_t * a);
double soc_gemv_row_a16_double(uint32_t fmt, uint32_t cols, const uint8_t * w, const uint8_t * a);

/* The float order of ggml_vec_dot_q4_0_q8_0_generic, unfused: sum += (float) dot * (dw * da). */
float soc_gemv_row_q4_0_cpu_generic(uint32_t cols, const uint8_t * w, const uint8_t * a);

/* Test-vector file, version 2 (#104). All little-endian:
 *   soc_gemv_vec2_header
 *   rows weight records of format fmt          soc_weight_record_bytes(fmt, cols) each
 *   vecs activation records of format act_fmt  soc_act_record_bytes(act_fmt, cols) each
 *   vecs x rows float: exact golden results    (soc_gemv_exact_job_act), vector-major
 *   vecs x rows float: a CPU reference         Q8_0: ggml's vec_dot of the host that wrote the file, on
 *                                               these same records. A16: soc_gemv_row_a16_double. Compare
 *                                               within soc_gemv_close(), not bit for bit
 * row_first: the matrix row of the file's first row (files hold all rows unless the tool was told
 * otherwise; rows are contiguous). act_fmt (SOC_ACT_*) was a zero reserved field before A16, so #104's
 * files read as Q8_0. */
#define SOC_GEMV_VEC2_MAGIC "SOCGEMV2"

typedef struct {
    char     magic[8];
    uint32_t fmt;
    uint32_t rows;
    uint32_t cols;
    uint32_t vecs;
    uint32_t row_first;
    uint32_t act_fmt;
    char     name[64];
} soc_gemv_vec2_header;

#ifdef __cplusplus
}
#endif

#endif /* SOC_GEMV_EXACT_H */
