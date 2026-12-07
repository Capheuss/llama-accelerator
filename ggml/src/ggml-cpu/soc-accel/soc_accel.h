#pragma once

// In-tree HAL for the SoC accelerator (PLAN.md section 6). Built only with GGML_SOC_ACCEL.
// Env: SOC_ACCEL=off|on|validate (default on), SOC_ACCEL_BACKEND=model|device (default device),
// SOC_ACCEL_STRICT=1 (abort instead of falling back).

#include "ggml.h"
#include "ggml-cpu-impl.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_soc_accel_mode {
    GGML_SOC_ACCEL_OFF,
    GGML_SOC_ACCEL_ON,
    GGML_SOC_ACCEL_VALIDATE,
};

enum ggml_soc_accel_fallback {
    GGML_SOC_ACCEL_FB_NOT_Q8_0,     // src0 is not Q8_0
    GGML_SOC_ACCEL_FB_SRC1_TYPE,    // src1 is not F32
    GGML_SOC_ACCEL_FB_SRC1_NONCONT, // src1 is not contiguous
    GGML_SOC_ACCEL_FB_TOO_WIDE,     // ne00 above the interface limit
    GGML_SOC_ACCEL_FB_NOT_PACKED,   // weights are not in the device arena, the op ran on the CPU instead
    GGML_SOC_ACCEL_FB_BACKEND,      // backend job failed, the op ran on the CPU instead
    GGML_SOC_ACCEL_FB_COUNT,
};

struct ggml_soc_accel_stats {
    int64_t jobs;                   // GEMV jobs: one per weight matrix and activation column
    int64_t rows;
    int64_t fallbacks[GGML_SOC_ACCEL_FB_COUNT];
    int64_t validated_rows;
    int64_t bad_rows;               // validate mode: rows outside tolerance
};

// A backend runs one GEMV: out[r] = dot(row r of w, act) for r < rows. w rows are w_stride bytes apart,
// both w and act are Q8_0 with ne00 elements per row. Returns 0 on success, 1 when the input cannot run
// on the device (the op falls back to the CPU, also in strict mode), and -1 on a device failure.
struct ggml_soc_accel_backend {
    const char * name;
    int64_t max_ne00;               // widest row the backend takes, wider ops use the stock path
    int  (*init)(void);
    int  (*gemv)(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out);
};

// Device backend: persistent driver buffers and register polling through /dev/soc_accel.
int soc_accel_dev_init(void);
const char * soc_accel_dev_error(void);
// 0 = done, 1 = weights not packed or non-finite activation (CPU fallback), -1 = device failure
int soc_accel_dev_batch(const void * w, size_t stride, int64_t rows, int64_t cols, const void * act, size_t act_stride, float * out, size_t out_stride, uint32_t vecs);
int soc_accel_dev_prepare(const void * w, size_t stride, int64_t rows, int64_t cols);
void ggml_soc_accel_prepare(struct ggml_cgraph * graph);
int soc_accel_dev_gemv(const void * w, size_t w_stride, int64_t rows, int64_t ne00, const void * act, float * out);
// v3 (INTERFACE.md 11): the loaded design's code if its core has the engine, else 0; the model image once; one token job,
// its logits converted to F32 into out (vocab floats) unless out is NULL. 0, or -1 (the device is disabled).
uint32_t soc_accel_dev_v3_design(void);
int soc_accel_dev_engine_load(const void * image, uint32_t bytes, uint32_t layers, uint32_t vocab);
int soc_accel_dev_engine_token(uint32_t token, uint32_t pos, float * out);
// #119: the same job in two halves. _start returns while the engine runs (finishing any job still outstanding
// first); _finish waits for it and converts the logits into the out given to _start (0 if none is outstanding).
int soc_accel_dev_engine_token_start(uint32_t token, uint32_t pos, float * out);
// If requested, return the first maximum of the converted logits, or -1 when no logits were converted.
int soc_accel_dev_engine_token_finish(int32_t * greedy);
// #119: the outstanding (or last finished, not yet converted) job's logits go to out; see soc_accel_driver.c.
int soc_accel_dev_engine_set_out(float * out);
bool soc_accel_dev_engine_pending(void);

void ggml_soc_accel_init(void);
void ggml_soc_accel_set_mode(enum ggml_soc_accel_mode mode);
enum ggml_soc_accel_mode ggml_soc_accel_get_mode(void);
bool ggml_soc_accel_on_device(void); // the device backend, and its device came up
bool ggml_soc_accel_on_model(void);
void ggml_soc_accel_set_backend(const struct ggml_soc_accel_backend * backend); // tests only
void ggml_soc_accel_get_stats(struct ggml_soc_accel_stats * out);
int64_t ggml_soc_accel_tensor_hits(const char * name);
void ggml_soc_accel_reset_stats(void);

// Runs the whole op on thread 0 and returns true, or returns false untouched so the stock path runs.
// The decision depends only on dst and the mode, so every thread of the op agrees.
bool ggml_soc_accel_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// Test hook, reached through ggml_backend_reg_get_proc_address(reg, "ggml_backend_soc_accel_api").
struct ggml_soc_accel_api {
    void    (*set_mode)(enum ggml_soc_accel_mode);
    void    (*set_backend)(const struct ggml_soc_accel_backend *);
    void    (*set_strict)(bool);
    void    (*get_stats)(struct ggml_soc_accel_stats *);
    int64_t (*tensor_hits)(const char *);
    void    (*reset_stats)(void);
};
const struct ggml_soc_accel_api * ggml_soc_accel_get_api(void);

#ifdef __cplusplus
}
#endif
