/* Q8_0 GEMV golden model. Spec: soc/docs/INTERFACE.md sections 3 and 8. No ggml dependency. */
#ifndef SOC_GEMV_Q8_0_H
#define SOC_GEMV_Q8_0_H

#include <stddef.h>
#include <stdint.h>

#include "soc_accel_regs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Same layout as ggml block_q8_0: FP16 scale bits, then 32 int8 values. */
typedef struct {
    uint16_t d;
    int8_t qs[SOC_ACCEL_BLOCK];
} soc_q8_0_block;

float soc_fp16_to_fp32(uint16_t h);

/* Record layout conversion (INTERFACE.md 3.1): one row of nb = cols/32 blocks <-> one record. */
void soc_gemv_pack_row(uint32_t cols, const soc_q8_0_block * blocks, uint8_t * record);
void soc_gemv_unpack_row(uint32_t cols, const uint8_t * record, soc_q8_0_block * blocks);

/* One row in each summation order. w and a are records.
 * The CPU orders depend on whether the compiler fused multiply and add, so it is a parameter. */
float soc_gemv_row_hw(uint32_t cols, const uint8_t * w, const uint8_t * a);
/* ggml_vec_dot_q8_0_q8_0_generic. fused != 0: sum = fma(dot, scale, sum). */
float soc_gemv_row_cpu_generic(uint32_t cols, const uint8_t * w, const uint8_t * a, int fused);
/* ggml NEON path on a core without the dot-product extension (A53). fused: SOC_GEMV_FUSED_* bits. */
#define SOC_GEMV_FUSED_LANES 1
#define SOC_GEMV_FUSED_TAIL  2
float soc_gemv_row_cpu_neon(uint32_t cols, const uint8_t * w, const uint8_t * a, int fused);

/* One job in hardware order (INTERFACE.md sections 1, 3.2 to 3.4).
 * w:   rows weight records, stride SOC_ACCEL_RECORD_BYTES(cols)
 * a:   vecs activation records, stride SOC_ACCEL_RECORD_BYTES(cols)
 * res: vecs result arrays; array v starts SOC_GEMV_RES_STRIDE(rows) floats after array v-1.
 * Writes only res[v][0 .. rows-1]; the tail of each array (hardware: undefined) is left as it was. */
#define SOC_GEMV_RES_STRIDE(rows) (SOC_ACCEL_RESULT_BYTES(rows) / 4u)
void soc_gemv_hw_job(uint32_t rows, uint32_t cols, uint32_t vecs, const uint8_t * w, const uint8_t * a, float * res);
/* Single-vector job: soc_gemv_hw_job with vecs = 1. */
void soc_gemv_hw(uint32_t rows, uint32_t cols, const uint8_t * w, const uint8_t * a, float * res);

/* Tolerance between two summation orders (INTERFACE.md section 8):
 * |x - y| <= 2 * (nb + SOC_GEMV_TOL_EXTRA) * 2^-24 * S, S = sum over elements of |w_j * a_j| * |dw_b * da_b|. */
#define SOC_GEMV_TOL_EXTRA 6
double soc_gemv_row_abs_sum(uint32_t cols, const uint8_t * w, const uint8_t * a);
double soc_gemv_tol(uint32_t cols, double abs_sum);
int    soc_gemv_close(float x, float y, uint32_t cols, double abs_sum);

/* Test-vector file: header, rows weight records, one activation record. All little-endian. */
#define SOC_GEMV_VEC_MAGIC "SOCGEMV1"

typedef struct {
    char     magic[8];
    uint32_t rows;
    uint32_t cols;
    uint32_t seed;
    uint32_t reserved;
    char     name[64];
} soc_gemv_vec_header;

#ifdef __cplusplus
}
#endif

#endif /* SOC_GEMV_Q8_0_H */
